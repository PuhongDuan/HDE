import torch
import torch.nn as nn
from einops import rearrange
import math


# 一个辅助函数，用于获取时间步编码
class TimestepEmbedding(nn.Module):
    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device)
        args = t[:, None].float() * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding


# DiT Block，带有AdaLN的核心组件
class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

        # AdaLN的核心：一个MLP，用于从条件向量中预测出LayerNorm的缩放和位移参数
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True)
        )

    def forward(self, x, c):
        # c 是融合了时间和类别信息的条件向量
        # 预测出6个参数：两个norm层的scale和bias，以及MLP前的一个gate
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        # 自适应归一化 + 自注意力
        x_norm1 = self.norm1(x)
        x_norm1 = x_norm1 * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_output, _ = self.attn(x_norm1, x_norm1, x_norm1)
        x = x + gate_msa.unsqueeze(1) * self.dropout(attn_output)

        # 自适应归一化 + MLP
        x_norm2 = self.norm2(x)
        x_norm2 = x_norm2 * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        mlp_output = self.mlp(x_norm2)
        x = x + gate_mlp.unsqueeze(1) * self.dropout(mlp_output)

        return x


# 完整的多模态扩散Transformer模型
class MM_DiT(nn.Module):
    def __init__(self, *,
                 patch_size,
                 hsi_channels,
                 lidar_channels,
                 dim,
                 depth,
                 heads,
                 mlp_dim,
                 clip_embedding_dim,
                 dropout=0.1):
        """
        Args:
            patch_size (int): 输入图像块的边长 (例如 11)。
            hsi_channels (int): HSI波段数。
            lidar_channels (int): LiDAR通道数。
            dim (int): Transformer内部的工作维度 (d_model)。
            depth (int): Transformer编码器的层数。
            heads (int): 多头注意力的头数。
            mlp_dim (int): MLP层的隐藏维度。
            clip_embedding_dim (int): MultiModalCLIP模型输出的图像特征维度。
        """
        super().__init__()
        self.patch_h = patch_size
        self.patch_w = patch_size
        self.num_pixels = patch_size ** 2
        self.in_channels = hsi_channels + lidar_channels
        self.dim = dim

        # --- 1. 输入处理 ---
        # 线性投影层，将每个像素的 (C_hsi+C_lidar) 个通道映射到Transformer维度'dim'
        self.pixel_projection = nn.Linear(self.in_channels, dim)
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_pixels, dim))

        # --- 2. 条件注入 ---
        # 时间步编码
        self.time_embedding = nn.Sequential(
            TimestepEmbedding(dim),
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )
        # 类别条件 (CLIP image_feature) 编码
        self.class_embedding = nn.Sequential(
            nn.Linear(clip_embedding_dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

        # --- 3. Transformer骨干 ---
        self.transformer_blocks = nn.ModuleList(
            [DiTBlock(dim, heads, mlp_dim, dropout) for _ in range(depth)]
        )

        # --- 4. 输出重建 ---
        # 最终的LayerNorm和线性投影层，将序列投影回原始像素维度
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_projection = nn.Linear(dim, self.in_channels, bias=True)

        # 初始化AdaLN的参数
        self.initialize_weights()

    def initialize_weights(self):
        # 初始化为零，确保在训练开始时AdaLN块是恒等映射
        for block in self.transformer_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        # 初始化输出层
        nn.init.constant_(self.final_projection.weight, 0)
        nn.init.constant_(self.final_projection.bias, 0)

    def forward(self, noisy_hsi, noisy_lidar, t, class_conditions):
        """
        Args:
            noisy_hsi (Tensor): 加噪后的HSI patch, shape (B, C_hsi, H, W)
            noisy_lidar (Tensor): 加噪后的LiDAR patch, shape (B, C_lidar, H, W)
            t (Tensor): 时间步, shape (B,)
            class_conditions (Tensor): 从MultiModalCLIP提取的图像特征, shape (B, clip_embedding_dim)
        """
        # 1. 输入处理
        x = torch.cat([noisy_hsi, noisy_lidar], dim=1)  # (B, C_hsi+C_lidar, H, W)
        x = rearrange(x, 'b c h w -> b (h w) c')  # (B, num_pixels, C_hsi+C_lidar)
        x = self.pixel_projection(x)  # (B, num_pixels, dim)
        x += self.pos_embedding  # 添加位置编码

        # 2. 条件注入
        t_embed = self.time_embedding(t)  # (B, dim)
        c_embed = self.class_embedding(class_conditions)  # (B, dim)
        cond = t_embed + c_embed  # 融合条件

        # 3. Transformer骨干网络处理
        for block in self.transformer_blocks:
            x = block(x, cond)

        # 4. 输出重建
        x = self.final_norm(x)
        x = self.final_projection(x)  # (B, num_pixels, C_hsi+C_lidar)

        # 恢复空间结构
        pred_noise = rearrange(x, 'b (h w) c -> b c h w', h=self.patch_h, w=self.patch_w)

        return pred_noise
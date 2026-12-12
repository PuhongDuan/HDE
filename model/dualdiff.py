import math

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, repeat
import torch.nn.functional as F

from model.CLIP_Pro import VisionTransformerEncoder, TransformerEncoderLayer


# 扩散模型工具
def patchify(imgs, imgs_LIDAR, size):
    """
    imgs: (N, 3, H, W)
    x: (N, L, patch_size**2 *3)
    将 [B, C, H, W] 的图像，转换成 [B, N, D_patch] 的patch序列
    N 是patch数量，D_patch 是每个patch展平后的维度
    """
    p = size
    p_LIDAR = size

    h = imgs.shape[2] // p
    w = imgs.shape[3] // p

    x = imgs.reshape(shape=(imgs.shape[0], imgs.shape[1], h, p, w, p))
    x = torch.einsum('nchpwq->nhwpqc', x)
    x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * imgs.shape[1]))

    x_LIDAR = imgs_LIDAR.reshape(shape=(imgs_LIDAR.shape[0], imgs_LIDAR.shape[1], h, p_LIDAR, w, p_LIDAR))
    x_LIDAR = torch.einsum('nchpwq->nhwpqc', x_LIDAR)
    x_LIDAR = x_LIDAR.reshape(shape=(imgs_LIDAR.shape[0], h * w, p_LIDAR**2 * imgs_LIDAR.shape[1]))
    return x, x_LIDAR


def DDPM_LOSS(model_output, model_output_LIDAR, target, target_LIDAR, mask , mask_LIDAR, size):
    model_output, model_output_LIDAR = patchify(model_output, model_output_LIDAR, size)
    target, target_LIDAR = patchify(target, target_LIDAR, size)

    # 计算模型输出的每个patch与目标每个patch之间的均方误差（MSE）
    # dim=-1 在每个patch的内部像素/通道维度上求了平均
    # loss_mse 的形状是 [B, N]，它的每个元素 (i, j) 代表了第i个样本的第j个patch的重构误差
    loss_mse = ((target - model_output) ** 2).mean(dim=-1)
    loss_mse_LIDAR = ((target_LIDAR - model_output_LIDAR) ** 2).mean(dim=-1)
    # MAE的标准损失
    # mask 是 [B, N] 的掩码
    # loss_mse * mask只保留被遮盖patch的误差
    # .sum() / mask.sum()计算所有被遮盖patch的平均重构误差
    loss_mse_m = (loss_mse * mask).sum() / mask.sum()
    loss_mse_LIDAR_m = (loss_mse_LIDAR * mask_LIDAR).sum() / mask_LIDAR.sum()
    # 创建一个与mask完全相反的掩码
    # visible 只标记了可见patch位置的掩码
    visible = torch.zeros_like(mask)
    visible_LIDAR = torch.zeros_like(mask_LIDAR)
    zeros_mask = torch.eq(mask, 0)
    ones_mask = torch.logical_not(zeros_mask)
    visible[zeros_mask] = 1
    visible[ones_mask] = 0
    zeros_mask = torch.eq(mask_LIDAR, 0)
    ones_mask = torch.logical_not(zeros_mask)
    visible_LIDAR[zeros_mask] = 1
    visible_LIDAR[ones_mask] = 0
    # 计算所有可见patch的平均重构误差
    loss_mse_v = (loss_mse * visible).sum() / visible.sum()
    loss_mse_LIDAR_v = (loss_mse_LIDAR * visible_LIDAR).sum() / visible_LIDAR.sum()


    # loss_mse_m: HSI在被遮盖区域的重构损失 (MAE标准损失)
    # loss_mse_LIDAR_m: LiDAR在被遮盖区域的重构损失
    # loss_mse_v: HSI在可见区域的重构损失 (非标准)
    # loss_mse_LIDAR_v: LiDAR在可见区域的重构损失 (非标准)
    return loss_mse_m, loss_mse_LIDAR_m, loss_mse_v, loss_mse_LIDAR_v

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2)

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class Pretrain_Model(nn.Module):
    def __init__(self,
                 image_size, hsi_channels, lidar_channels,
                 encoder_dim, encoder_depth, encoder_heads, encoder_mlp_dim,
                 hsi_hid_chans = 64, lidar_hid_chans = 64,
                 decoder_dim = 128, decoder_depth = 2, decoder_heads = 4, decoder_mlp_dim = 256,
                 masking_ratio = 0.75):
        super().__init__()
        '''
        hsi_hid_chans和lidar_hid_chans分别是降维和升维后的维度
        '''
        self.masking_ratio = masking_ratio

        # 编码器
        # --- 通道降维hsi---
        self.dimen_redu_hsi = nn.Sequential(
            nn.Conv2d(hsi_channels, hsi_hid_chans, kernel_size=1),
            nn.BatchNorm2d(hsi_hid_chans),
            nn.ReLU(inplace=True),
        )
        # --- 通道升维lidar---
        self.dimen_redu_lidar = nn.Sequential(
            nn.Conv2d(lidar_channels, lidar_hid_chans, kernel_size=1),
            nn.BatchNorm2d(lidar_hid_chans),
            nn.ReLU(inplace=True),
        )

        self.encoder = VisionTransformerEncoder(
            patch_size=image_size,
            hsi_channels=hsi_hid_chans,
            lidar_channels=lidar_hid_chans,
            dim=encoder_dim,
            depth=encoder_depth,
            heads=encoder_heads,
            mlp_dim=encoder_mlp_dim
        )
        # --- 时间步嵌入模块 ---
        self.t_embedder_hsi = TimestepEmbedder(encoder_dim)
        self.t_embedder_lidar = TimestepEmbedder(encoder_dim)


        # 解码器
        # --- 解码器 ---
        num_pixels = image_size ** 2

        # HSI 解码器(Decoder A)
        self.decoder_embed_hsi = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token_hsi = nn.Parameter(torch.randn(1, 1, decoder_dim))
        self.decoder_pos_embedding_hsi = nn.Parameter(torch.randn(1, num_pixels + 1, decoder_dim))
        self.decoder_blocks_hsi = nn.ModuleList(
            [TransformerEncoderLayer(decoder_dim, decoder_heads, decoder_mlp_dim) for _ in range(decoder_depth)]
        )
        self.decoder_norm_hsi = nn.LayerNorm(decoder_dim)
        self.decoder_pred_hsi = nn.Linear(decoder_dim, hsi_hid_chans)

        # LiDAR 解码器(Decoder B)
        self.decoder_embed_lidar = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token_lidar = nn.Parameter(torch.randn(1, 1, decoder_dim))
        self.decoder_pos_embedding_lidar = nn.Parameter(torch.randn(1, num_pixels + 1, decoder_dim))
        self.decoder_blocks_lidar = nn.ModuleList(
            [TransformerEncoderLayer(decoder_dim, decoder_heads, decoder_mlp_dim) for _ in range(decoder_depth)]
        )
        self.decoder_norm_lidar = nn.LayerNorm(decoder_dim)
        self.decoder_pred_lidar = nn.Linear(decoder_dim, lidar_hid_chans)

    # --- 辅助函数 ---
    def patchify(self, imgs_hsi, imgs_lidar):
        """将图像 [B, C, H, W] 转换为token序列 [B, L, C]。"""
        hsi_tokens = rearrange(imgs_hsi, 'b c h w -> b (h w) c') if imgs_hsi is not None else None
        lidar_tokens = rearrange(imgs_lidar, 'b c h w -> b (h w) c') if imgs_lidar is not None else None
        return hsi_tokens, lidar_tokens

    def unpatchify(self, tokens, h, w):
        """将token序列 [B, L, C] 恢复为图像 [B, C, H, W]。"""
        return rearrange(tokens, 'b (h w) c -> b c h w', h=h, w=w)

    def random_masking(self, x_hsi, x_lidar, mask_ratio):
        """执行独立的、非对称的随机掩码。"""
        # HSI Masking
        N_hsi, L_hsi, D_hsi = x_hsi.shape
        len_keep_hsi = int(L_hsi * (1 - mask_ratio))
        noise_hsi = torch.rand(N_hsi, L_hsi, device=x_hsi.device)
        ids_shuffle_hsi = torch.argsort(noise_hsi, dim=1)
        ids_restore_hsi = torch.argsort(ids_shuffle_hsi, dim=1)
        ids_keep_hsi = ids_shuffle_hsi[:, :len_keep_hsi]
        x_hsi_visible = torch.gather(x_hsi, dim=1, index=ids_keep_hsi.unsqueeze(-1).expand(-1, -1, D_hsi))
        mask_hsi = torch.ones([N_hsi, L_hsi], device=x_hsi.device);
        mask_hsi.scatter_(dim=1, index=ids_keep_hsi, value=0)
        mask_hsi = torch.gather(mask_hsi, dim=1, index=ids_restore_hsi)

        # LiDAR Masking (LDS2AE的逻辑 不对称mask)
        N_lidar, L_lidar, D_lidar = x_lidar.shape
        len_keep_lidar = int(L_lidar * (1 - mask_ratio))
        noise_lidar = torch.rand(N_lidar, L_lidar, device=x_lidar.device)
        ids_shuffle_lidar = torch.argsort(noise_lidar, dim=1)
        ids_restore_lidar = torch.argsort(ids_shuffle_lidar, dim=1)
        ids_keep_lidar = ids_restore_lidar[:, :len_keep_lidar]
        x_lidar_visible = torch.gather(x_lidar, dim=1, index=ids_keep_lidar.unsqueeze(-1).expand(-1, -1, D_lidar))
        mask_lidar = torch.ones([N_lidar, L_lidar], device=x_lidar.device);
        mask_lidar.scatter_(dim=1, index=ids_keep_lidar, value=0)
        mask_lidar = torch.gather(mask_lidar, dim=1, index=ids_restore_lidar)

        return x_hsi_visible, mask_hsi, ids_restore_hsi, x_lidar_visible, mask_lidar, ids_restore_lidar


    def forward_decoder_A(self, encoded_tokens, ids_restore):
        """HSI 解码器 (Decoder A) 的完整前向传播。"""
        b, n_vis, _ = encoded_tokens.shape;
        n_full = ids_restore.shape[1]
        tokens_dec = self.decoder_embed_hsi(encoded_tokens)
        full_seq = torch.cat([tokens_dec[:, 1:, :], self.mask_token_hsi.repeat(b, n_full - (n_vis - 1), 1)], dim=1)
        full_seq = torch.gather(full_seq, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, tokens_dec.shape[-1]))
        full_seq = torch.cat([tokens_dec[:, :1, :], full_seq], dim=1)
        full_seq += self.decoder_pos_embedding_hsi
        for blk in self.decoder_blocks_hsi:
            full_seq = blk(full_seq)
        decoded_tokens = self.decoder_norm_hsi(full_seq)
        return self.decoder_pred_hsi(decoded_tokens)

    def forward_decoder_B(self, encoded_tokens, ids_restore):
        """LiDAR 解码器 (Decoder B) 的完整前向传播。"""
        b, n_vis, _ = encoded_tokens.shape;
        n_full = ids_restore.shape[1]
        tokens_dec = self.decoder_embed_lidar(encoded_tokens)
        full_seq = torch.cat([tokens_dec[:, 1:, :], self.mask_token_lidar.repeat(b, n_full - (n_vis - 1), 1)], dim=1)
        full_seq = torch.gather(full_seq, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, tokens_dec.shape[-1]))
        full_seq = torch.cat([tokens_dec[:, :1, :], full_seq], dim=1)
        full_seq += self.decoder_pos_embedding_lidar
        for blk in self.decoder_blocks_lidar:
            full_seq = blk(full_seq)
        decoded_tokens = self.decoder_norm_lidar(full_seq)
        return self.decoder_pred_lidar(decoded_tokens)

    def forward_loss(self, true_imgs_reduced, pred_tokens_with_cls, mask):
        """计算单个模态在降维空间的重构损失。"""
        target_pixels, _ = self.patchify(true_imgs_reduced, None)
        pred_pixels = pred_tokens_with_cls[:, 1:, :]
        loss = (pred_pixels - target_pixels) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / (mask.sum() + 1e-8)  # 避免除以零
        return loss

    def forward(self, hsi_noisy: torch.Tensor, lidar_noisy: torch.Tensor, t: torch.Tensor):
        # 通道降维
        hsi_reduced = self.dimen_redu_hsi(hsi_noisy)
        lidar_reduced = self.dimen_redu_lidar(lidar_noisy)

        # 序列化 b h*w c
        hsi_tokens_full, lidar_tokens_full = self.patchify(hsi_reduced, lidar_reduced)

        # 独立掩码
        hsi_visible, mask_hsi, ids_restore_hsi, lidar_visible, mask_lidar, ids_restore_lidar = \
            self.random_masking(hsi_tokens_full, lidar_tokens_full, self.masking_ratio)

        #  准备时间步嵌入
        t_token_hsi = self.t_embedder_hsi(t.squeeze()).unsqueeze(1)
        t_token_lidar = self.t_embedder_lidar(t.squeeze()).unsqueeze(1)

        # 编码 调用Encoder
        encoded_hsi, encoded_lidar = self.encoder(
            hsi_tokens=hsi_visible,
            lidar_tokens=lidar_visible,
            t_token_hsi=t_token_hsi,
            t_token_lidar=t_token_lidar
        )

        # 解码
        decoded_hsi_same = self.forward_decoder_A(encoded_hsi, ids_restore_hsi)
        decoded_lidar_same = self.forward_decoder_B(encoded_lidar, ids_restore_lidar)
        decoded_hsi_cross = self.forward_decoder_A(encoded_lidar, ids_restore_hsi)
        decoded_lidar_cross = self.forward_decoder_B(encoded_hsi, ids_restore_lidar)

        # 损失计算
        loss_hsi = self.forward_loss(hsi_reduced, decoded_hsi_same, mask_hsi)
        loss_lidar = self.forward_loss(lidar_reduced, decoded_lidar_same, mask_lidar)
        loss_hsi_cross = self.forward_loss(hsi_reduced, decoded_hsi_cross, mask_hsi)
        loss_lidar_cross = self.forward_loss(lidar_reduced, decoded_lidar_cross, mask_lidar)

        # 返回四种损失值
        return loss_hsi, loss_lidar, loss_hsi_cross, loss_lidar_cross
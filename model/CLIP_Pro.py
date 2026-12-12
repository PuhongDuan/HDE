import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, repeat

try:
    import clip
    from clip.simple_tokenizer import SimpleTokenizer
except Exception:
    clip = None
    SimpleTokenizer = None
from typing import Union, List


'''
每个任务都共享一个视觉主干，但是独享adapter+projection_head
不加提示池了
'''

# 一个标准transformer层，包含自注意力和前馈网络
class TransformerEncoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_dim, dropout=0.5):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Multi-head Self-attention
        attn_output, _ = self.attn(x, x, x)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)

        # Feed-forward network
        mlp_output = self.mlp(x)
        x = x + self.dropout(mlp_output)
        x = self.norm2(x)
        return x


# 视觉分支
class VisionTransformerEncoder(nn.Module):
    """
    双流视觉特征编码器。
    不包含Prompt和最终的投影头。
    """

    def __init__(self, *, patch_size, hsi_channels, lidar_channels=1,
                 dim=256, depth=4, heads=8, mlp_dim=512,
                 reduced_dim=64,
                 ):
        """
        视觉分支（双transformer）
        Args:
            patch_size (int): 输入图像块的边长 (例如 11)。
            hsi_channels (int): HSI波段数。
            lidar_channels (int): LiDAR通道数。
            dim (int): Transformer内部的工作维度。
            depth (int): Transformer编码器的层数。
            heads (int): 多头注意力的头数。
            mlp_dim (int): MLP层的隐藏维度。
            embedding_dim (int): 最终输出的CLIP嵌入维度。
            dropout (float): Dropout比率。
            prompt_length（int）： 每个独立提示的长度 (token数)
            prompt_pool_size（int）：提示池中有多少个不同的提示可供选择
            top_k（int）：每次查询时，选择多少个最相关的提示
        """
        super().__init__()
        num_pixels = patch_size ** 2

        # 使用降维后的通道数。
        self.to_embedding_hsi = nn.Linear(hsi_channels, dim)
        # --- HSI 分支 ---
        # HSI 分支的预处理
        self.pos_embedding_hsi = nn.Parameter(torch.randn(1, num_pixels + 1, dim))
        self.cls_token_hsi = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer_hsi = nn.Sequential(
            *[TransformerEncoderLayer(dim, heads, mlp_dim) for _ in range(depth)]
        )

        # # --- LiDAR 分支 ---
        # lidar嵌入
        self.to_embedding_lidar = nn.Linear(lidar_channels, dim)
        self.pos_embedding_lidar = nn.Parameter(torch.randn(1, num_pixels + 1, dim))
        self.cls_token_lidar = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer_lidar = nn.Sequential(
            *[TransformerEncoderLayer(dim, heads, mlp_dim) for _ in range(depth)]
        )

    def forward(self, hsi_tokens, lidar_tokens, t_token_hsi=None, t_token_lidar=None):
        """
        hsi_tokens  b h*w [B, L, reduced_dim]
        lidar_tokens b h*w [B, L, reduced_dim]
        输入是转换成的token流
        """
        # a.初步嵌入(to_embedding): [B, L, hid_c] -> [B, L, vit_dim]
        hsi_embed = self.to_embedding_hsi(hsi_tokens)
        # HSI 流
        b_hsi, n_hsi, _ = hsi_embed.shape
        cls_tokens_hsi = repeat(self.cls_token_hsi, '() n d -> b n d', b=b_hsi)
        # 注入时间步t_token
        if t_token_hsi is not None:
            cls_tokens_hsi = cls_tokens_hsi + t_token_hsi
        x_hsi = torch.cat((cls_tokens_hsi, hsi_embed), dim=1)
        x_hsi += self.pos_embedding_hsi[:, :(n_hsi + 1)]
        features_hsi = self.transformer_hsi(x_hsi)

        # LiDAR 流
        # a.初步嵌入(to_embedding): [B, L, hid_c] -> [B, L, vit_dim]
        lidar_embed = self.to_embedding_lidar(lidar_tokens)
        b_lidar, n_lidar, _ = lidar_embed.shape
        cls_tokens_lidar = repeat(self.cls_token_lidar, '() n d -> b n d', b=b_lidar)
        if t_token_lidar is not None:
            cls_tokens_lidar = cls_tokens_lidar + t_token_lidar
        x_lidar = torch.cat((cls_tokens_lidar, lidar_embed), dim=1)
        x_lidar += self.pos_embedding_lidar[:, :(n_lidar + 1)]
        features_lidar = self.transformer_lidar(x_lidar)

        return features_hsi, features_lidar

def local_tokenize(texts: Union[str, List[str]], tokenizer, context_length: int = 77) -> torch.Tensor:
    """
    一个使用本地分词器实例的 tokenize 函数。
    """
    if isinstance(texts, str):
        texts = [texts]
    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + tokenizer.encode(text) + [eot_token] for text in texts]
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            tokens = tokens[:context_length]
            tokens[-1] = eot_token
        result[i, :len(tokens)] = torch.tensor(tokens)
    return result


@torch.no_grad()
def get_text_feature_from_local(
        DATASET_NAME: str,
        local_clip_path: str = "./clip_models"
):
    """
    完全从本地文件夹加载CLIP模型和分词器，并编码文本。

    Args:
        DATASET_NAME (str): 数据集名称，用于选择文本描述。
        local_clip_path (str): 存放CLIP模型和BPE字典的本地文件夹路径。
    """
    # 1. 定义模型和字典文件的具体路径
    model_name = "ViT-B/32"
    model_file = os.path.join(local_clip_path, model_name.replace('/', '-') + ".pt")
    vocab_file = os.path.join(local_clip_path, "bpe_simple_vocab_16e6.txt.gz")

    if clip is None or SimpleTokenizer is None:
        raise RuntimeError("CLIP text branch is unavailable. The textless training pipeline does not require it.")

    if not os.path.exists(model_file) or not os.path.exists(vocab_file):
        raise FileNotFoundError(f"请确保模型文件 '{model_file}' 和词汇表文件 '{vocab_file}' 都存在！")

    # 2. 选择文本描述
    if DATASET_NAME == "Trento":
        text_descriptions = [
            'A sample of Apple trees. Apple trees are deciduous fruit trees with medium-sized stature and broad, spreading canopies. They bear glossy green oval leaves with serrated edges. They thrive in orchards or farmlands, with the ground supporting their roots. Surrounding roads aid in transporting apples',
            'A sample of Buildings. Buildings vary in size, designs, and materials like concrete, brick, wood, and glass. They stand firmly on the ground with rooted foundations. Roads connect buildings and amenities for accessibility. In urban areas, buildings form cityscapes with roads and green spaces, including parks and woods.',
            'A sample of Ground. The ground, composed of soil, rocks, and geological materials, serves as the foundation for buildings, roads, and vineyards. It nurtures apple trees and plants in woods, supporting their growth. Roads connect vineyards and apple orchards, passing through various locations.',
            'A sample of Woods. The ground supports tree and vegetation growth in woods. Roads may pass through or surround woods. Woods are a habitat for wildlife, including pollinators that benefit apple trees and vineyards.',
            'A sample of Vineyard. Vineyards are cultivated areas dedicated to growing grapevines for wine production or other purposes. Ground supports grapevines in vineyards. Roads aid grape transportation. Vineyards border woods with diverse flora and fauna.',
            'A sample of Roads. Roads are designed pathways for vehicular and pedestrian traffic. They vary in size and construction materials, including asphalt, concrete, or grave. Roads connect landscapes - orchards, vineyards, and woods. ',
            ]
    elif DATASET_NAME == "Houston2013":
        text_descriptions = [
            'A sample of Health grass. Health grass is recognized by its vibrant green color, indicating robust growth and well-maintained condition. It usually flourishes near water bodies and trees, thriving in well-watered and sunny areas.',
            'A sample of Stressed grass. Stressed grass looks pale or faded due to lack of water or heavy foot traffic. It is commonly found near residential or commercial areas with frequent human activity.',
            'A sample of Synthetic grass. Synthetic grass always looks the same because it is made from artificial materials. It is widely used in sports facilities and artificial landscapes as a low-maintenance alternative to natural grass.',
            'A sample of Synthetic Tree. Trees have a strong trunk and a wide canopy of leaves. They are frequently seen in green spaces, parks, residential areas, and along streets, offering shade and beautifying the urban environment.',
            'A sample of Soil. Soil forms the surface of the ground, providing a foundation for the growth of vegetation. Its characteristics, including texture and composition, may vary throughout the image.',
            'A sample of Water. Water denotes various water bodies like lakes, rivers, and ponds. It is frequently bordered by healthy grass and trees, serving as a vital water source for vegetation.',
            'A sample of Residential. Residential areas consist of housing structures and are typically situated near commercial areas and road networks.',
            'A sample of Commercial. Commercial areas are characterized by various business activities and are commonly located along roads and highways.',
            'A sample of Road. Roads traverse the image, connecting different areas and serving as a vital transportation network.',
            'A sample of Highway. Highways are major arterial roads designed for high-volume traffic and long-distance travel.',
            'A sample of Railway. Railways are transportation routes for trains and may run parallel to roads or cross the image, connecting urban areas.',
            'A sample of Parking lot 1. Parking lot 1 represents areas designated for vehicle parking. It may be smaller and commonly found near residential or commercial zones',
            'A sample of Parking lot 2. Parking lot 2 represents areas designated for vehicle parking. It may be larger and situated near commercial areas or sports facilities.',
            'A sample of Tennis court. Tennis courts are specialized sports facilities designed exclusively for tennis activities.',
            'A sample of Running track. Running tracks are circular or oval tracks used for athletics and may be located in sports complexes or public grounds.',
            ]
    elif DATASET_NAME == "Houston2018":
        text_descriptions = [
            'A sample of Healthy grass. Healthy grass is a dense green vegetation surface with smooth texture and high chlorophyll response.',
            'A sample of Stressed grass. Stressed grass is vegetation with weaker green tone and mixed dry texture, often near lawns or open fields.',
            'A sample of Artificial turf. Artificial turf is a uniform synthetic green sports surface with regular texture and sharp boundaries.',
            'A sample of Evergreen trees. Evergreen trees are dense tree canopies with dark green spectral response and irregular spatial structure.',
            'A sample of Deciduous trees. Deciduous trees are broadleaf canopies with variable green tones and textured crown patterns.',
            'A sample of Bare earth. Bare earth is exposed soil or dirt with brown spectral response and rough open-surface texture.',
            'A sample of Water. Water is a smooth blue or dark surface with low reflectance and clear boundaries near land objects.',
            'A sample of Residential buildings. Residential buildings are small to medium roof structures arranged in neighborhood patterns.',
            'A sample of Non-residential buildings. Non-residential buildings are larger urban structures such as commercial or industrial roofs.',
            'A sample of Roads. Roads are elongated paved transportation surfaces with gray linear spatial patterns.',
            'A sample of Sidewalks. Sidewalks are narrow paved pedestrian surfaces adjacent to roads and buildings.',
            'A sample of Crosswalks. Crosswalks are marked pedestrian crossing surfaces with bright stripe-like patterns near roads.',
            'A sample of Major thoroughfares. Major thoroughfares are wide traffic corridors with strong linear geometry and complex lanes.',
            'A sample of Highways. Highways are broad high-speed road surfaces with large continuous paved areas and ramps.',
            'A sample of Railways. Railways are narrow linear transportation structures with rails and ballast patterns.',
            'A sample of Paved parking lots. Paved parking lots are gray impervious parking surfaces with regular vehicle-space patterns.',
            'A sample of Unpaved parking lots. Unpaved parking lots are open parking areas with soil, gravel, or mixed rough surfaces.',
            'A sample of Cars. Cars are small bright or dark vehicle objects with compact shapes on roads or parking lots.',
            'A sample of Trains. Trains are elongated vehicle objects located along railway tracks.',
            'A sample of Stadium seats. Stadium seats are regular rows of seating areas with distinctive repeated patterns.',
            ]
    elif DATASET_NAME == "Augsburg":
        text_descriptions = [
            'A sample of Forest. Typically green with complex textures from dense trees and vegetation, often bordering Low Plants and Water areas.',
            'A sample of Residential Area. Features various building colors and regular textures from houses and roads, adjacent to Commercial Areas and near Allotments.',
            'A sample of Industrial Area. Commonly gray or brown with hard textures from factories and machinery, similar to Commercial Areas but separated from Residential Areas.',
            'A sample of Low Plants. Primarily green with simple textures from grasslands and low shrubs, sharing natural environments with Forests and Water areas.',
            'A sample of Allotment. Varied colors with textures from soil, plants, and small structures, typically located within or near Residential Areas.',
            'A sample of Commercial Area. Diverse buildings with bright colors and varied textures like signs and glass facades, closely linked to Residential and Industrial Areas.',
            'A sample of Water. Typically blue or green with wave-like textures, often bordering Forests, Low Plants, and near Residential and Commercial Areas.',
            ]
    elif DATASET_NAME == "MUUFL":
        text_descriptions = [
            'A sample of Tree. Dense green textures from tall trees with irregular shapes, often near Grass and Water.',
            'A sample of Mostly Grass. Smooth green areas with uniform textures from lawns or fields, often surrounding Trees and Buildings.',
            'A sample of Mixed Ground Surface. Varied textures combining soil, grass, and artificial materials, typically found in open areas.',
            'A sample of Dirt and Sand. Brown or light yellow surfaces with rough textures, often near Roads or construction areas.',
            'A sample of Road Material. Gray or dark surfaces with linear patterns, used for vehicle and pedestrian transportation.',
            'A sample of Water. Blue or green smooth surfaces, sometimes with ripples, found in ponds or drainage areas.',
            'A sample of Building Shadow. Dark regions with sharp edges, typically adjacent to Buildings and varying with sun position.',
            'A sample of Building. Rectangular structures with diverse roof colors and textures, found in Residential or Industrial Areas.',
            'A sample of Sidewalk. Light-colored narrow surfaces with smooth textures, running alongside Roads and near Buildings.',
            'A sample of Yellow Curb. Distinct yellow linear markings at road edges, typically adjacent to Sidewalks or Parking Areas.',
            'A sample of Cloth Panels. Artificial rectangular surfaces with bright or uniform colors, often covering ground in test areas.'
        ]
    elif DATASET_NAME == "Berlin":
        text_descriptions = [
            'A sample of Forest. Typically dark or bright green with dense textures from tall trees and vegetation, often bordering Low Plants or Water areas.',
            'A sample of Residential Area. Contains houses with varied roof colors and regular block patterns, often connected by Roads and close to Allotments.',
            'A sample of Industrial Area. Large buildings and facilities, often gray or metallic, with hard textures and usually separated from Residential Areas.',
            'A sample of Low Plants. Mainly grasslands and small shrubs, showing smooth green textures, often surrounding Forests and Water.',
            'A sample of Soil. Bare ground with brown or reddish textures, found in construction sites, open spaces, or agricultural fields.',
            'A sample of Allotment. Small plots of land with visible soil, plants, and garden structures, usually adjacent to Residential Areas.',
            'A sample of Commercial Area. Dense buildings with diverse shapes, bright facades, and complex textures, often in city centers close to Residential and Industrial Areas.',
            'A sample of Water. Blue or green surfaces with smooth or rippled textures, found in rivers, lakes, or ponds, often near Forests and Low Plants.'
        ]
    else:
        raise Exception("Unsupported dataset name for CLIP class descriptions.")

    print(f"正在从本地文件夹 '{local_clip_path}' 加载CLIP组件...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 创建标准 PyTorch 模型。
    # jit=False 支持通过 state_dict 加载权重。
    model, _ = clip.load(model_file, device="cpu", jit=False)

    # 4. 加载本地权重文件
    model.to(device)
    model.eval()

    # 5. 【本地分词】实例化一个使用本地字典的分词器
    local_tokenizer = SimpleTokenizer(vocab_file)

    # 6. 使用本地分词函数
    tokenized_text = local_tokenize(text_descriptions, local_tokenizer).to(device)

    # 7. 使用加载了本地权重的模型进行编码
    text_features = model.encode_text(tokenized_text)

    # 8. 归一化
    text_features /= text_features.norm(dim=-1, keepdim=True)

    print("文本特征已通过本地CLIP模型成功编码。")
    return text_features


# 定义标准的Adapter模块
class Adapter(nn.Module):
    """
    标准的瓶颈式Adapter模块。
    输入dim 输出 dim 只是中间经过了瓶颈结构
    """
    def __init__(self, dim, bottleneck_dim, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return x + self.mlp(x) # 核心是残差连接


class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 门控网络，输入是拼接后的特征，输出是一个权重
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

    def forward(self, hsi_feat, sar_feat):
        # 1. 先将两个特征拼接
        combined = torch.cat((hsi_feat, sar_feat), dim=1)

        # 2. 通过门控网络，学习一个权重 g
        #    g 的值在 (0, 1) 之间
        g = self.gate(combined)

        # 3. 使用 g 来加权融合两个特征
        #    g 权重给了HSI，(1-g) 的权重就给了SAR
        fused_features = (g * hsi_feat) + ((1 - g) * sar_feat)

        return fused_features, g


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        # 注意力模块，其中一种模态作Q，另一种作K,V
        self.cross_attn_hsi_to_sar = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_sar_to_hsi = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, hsi_feat, sar_feat):
        # hsi_feat 和 sar_feat 都是 [batch_size, dim]
        # MultiheadAttention 需要 [batch, seq_len, dim] 的输入
        hsi_feat_seq = hsi_feat.unsqueeze(1)  # [B, 1, D]
        sar_feat_seq = sar_feat.unsqueeze(1)  # [B, 1, D]

        # 1. HSI "查询" SAR，得到SAR对HSI的增强信息
        hsi_enhanced, _ = self.cross_attn_hsi_to_sar(query=hsi_feat_seq, key=sar_feat_seq, value=sar_feat_seq)

        # 2. SAR "查询" HSI，得到HSI对SAR的增强信息
        sar_enhanced, _ = self.cross_attn_sar_to_hsi(query=sar_feat_seq, key=hsi_feat_seq, value=hsi_feat_seq)

        # 3. 将原始特征与增强后的特征融合
        #    使用残差连接和归一化
        fused_hsi = self.norm(hsi_feat + hsi_enhanced.squeeze(1))
        fused_sar = self.norm(sar_feat + sar_enhanced.squeeze(1))

        # 4. 最后将两个深度融合后的特征进行拼接
        final_fused = torch.cat((fused_hsi, fused_sar), dim=1)
        return final_fused


class MultiModalCLIP(nn.Module):
    def __init__(self, *, num_tasks, image_size, hsi_channels, lidar_channels=1,
                 vit_dim=256, vit_depth=4, vit_heads=8, mlp_dim=512,
                 # 最终输出的clip嵌入维度
                 final_embedding_dim=512,
                 # --- Adapter相关的超参数 ---
                 adapter_bottleneck_dim=64,
                 dropout=0.1,
                 # 降维参数
                 reduced_dim=64
                 ):
        super().__init__()
        # 增量任务数量
        self.num_tasks = num_tasks

        # hsi降维/lidar升维
        self.dimen_redu_hsi = nn.Sequential(
            nn.Conv2d(hsi_channels, reduced_dim, kernel_size=1),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True),
        )
        self.to_embedding_hsi = nn.Linear(reduced_dim, vit_dim)


        self.dimen_redu_lidar = nn.Sequential(
            nn.Conv2d(lidar_channels, reduced_dim, kernel_size=1),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True),
        )
        self.to_embedding_lidar = nn.Linear(reduced_dim, vit_dim)

        # 提取得到hsi和lidar的特征（所有任务共享）
        self.backbone = VisionTransformerEncoder(
            patch_size=image_size,
            hsi_channels=reduced_dim,
            lidar_channels=reduced_dim,
            dim=vit_dim,
            depth=vit_depth,
            heads=vit_heads,
            mlp_dim=mlp_dim
        )
        self.gated_fusion = GatedFusion(vit_dim)
        self.CrossAttentionFusion = CrossAttentionFusion(vit_dim)

        # 分别对每个任务的特征进行调整（每个任务独享） Adapter+projection_head
        backbone_output_dim = vit_dim
        self.adapter_input_dim = backbone_output_dim
        self.adapter_bottleneck_dim = adapter_bottleneck_dim
        self.adapter_dropout = dropout
        self.final_embedding_dim = final_embedding_dim
        # 每个任务的调整结构包括：adapter瓶颈结构+projection
        self.adapters = nn.ModuleList()
        for _ in range(num_tasks):
            adapter = self.create_adapter()

            self.adapters.append(adapter)


        # --- 3. 全局可学习参数 ---
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.classifier_weights = nn.ParameterDict()
        self.classifier_logit_biases = {}


    def create_adapter(self):
        return nn.Sequential(
            Adapter(dim=self.adapter_input_dim, bottleneck_dim=max(self.adapter_bottleneck_dim * 2, self.adapter_input_dim), dropout=self.adapter_dropout),
            nn.LayerNorm(self.adapter_input_dim),
            Adapter(dim=self.adapter_input_dim, bottleneck_dim=max(self.adapter_bottleneck_dim * 2, self.adapter_input_dim), dropout=self.adapter_dropout),
            nn.LayerNorm(self.adapter_input_dim),
            nn.Linear(self.adapter_input_dim, self.final_embedding_dim)
        )

    def ensure_classifiers(self, class_ids, init_features=None):
        param_device = next(self.parameters()).device
        for pos, class_id in enumerate(class_ids):
            key = str(int(class_id))
            if key in self.classifier_weights:
                continue
            if init_features is not None:
                init = init_features[pos].detach().float().clone().to(param_device)
            else:
                init = torch.randn(self.final_embedding_dim, device=param_device)
            init = F.normalize(init, p=2, dim=0)
            self.classifier_weights[key] = nn.Parameter(init)

    def classifier_matrix(self, class_ids):
        param_device = next(self.parameters()).device
        weights = [self.classifier_weights[str(int(class_id))].to(param_device) for class_id in class_ids]
        return F.normalize(torch.stack(weights, dim=0), p=2, dim=1)

    def add_adapter(self, clone_from=None):
        if clone_from is None:
            adapter = self.create_adapter()
        else:
            adapter = copy.deepcopy(self.adapters[int(clone_from)])
        adapter.to(next(self.parameters()).device)
        self.adapters.append(adapter)
        return len(self.adapters) - 1

    def ensure_adapter_count(self, count):
        while len(self.adapters) < count:
            self.add_adapter()

    def forward_features(self, hsi_data, lidar_data,return_gate=False):
        """
        从原始双模态图像提取 Backbone 通用特征。
        """
        # a. 降维/升维
        hsi_data = self.dimen_redu_hsi(hsi_data)
        lidar_data = self.dimen_redu_lidar(lidar_data)

        # b. 序列化
        hsi_tokens = rearrange(hsi_data, 'b c h w -> b (h w) c')
        lidar_tokens = rearrange(lidar_data, 'b c h w -> b (h w) c')


        # d. 经过backbone分别得到hsi和lidar特征
        features_hsi, features_lidar = self.backbone(hsi_tokens, lidar_tokens)

        cls_output_hsi = features_hsi[:, 0]
        cls_output_lidar = features_lidar[:, 0]

        # e. 特征融合
        fused_features, gate_weights = self.gated_fusion(cls_output_hsi, cls_output_lidar)

        if return_gate:
            return cls_output_hsi, cls_output_lidar, fused_features, gate_weights
        else:

            return fused_features


    def forward(self, hsi_data, lidar_data, task_id=None, adapter_id=None):
        fused_features = self.forward_features(hsi_data, lidar_data)


        # --- 训练路径 ---
        active_adapter_id = adapter_id
        if active_adapter_id is None and task_id is not None:
            active_adapter_id = task_id - 1
        if self.training and active_adapter_id is not None:
            # 只走当前任务的适配器
            current_adapter = self.adapters[task_id - 1]
            current_adapter = self.adapters[int(active_adapter_id)]
            image_embedding = current_adapter(fused_features)
            return image_embedding

        # --- 评估/验证路径 ---
        elif not self.training:
            # 并行通过所有适配器
            all_embeddings = []
            for adapter in self.adapters:  # 由调用方控制激活的适配器
                all_embeddings.append(adapter(fused_features))

            # 返回通用特征和所有适配器的输出
            return fused_features, all_embeddings

        else:
            raise ValueError("forward 参数不正确！训练时请提供 task_id。")

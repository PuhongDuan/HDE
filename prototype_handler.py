import numpy as np
import torch
from einops import rearrange
from torch import nn
from tqdm import tqdm

from datasets import MultiModalX
import torch.nn.functional as F


def _prototype_set(prototype, device=None):
    prototype = prototype.to(device) if device is not None else prototype
    if prototype.dim() == 1:
        prototype = prototype.unsqueeze(0)
    return F.normalize(prototype, p=2, dim=-1)


def _prototype_center(prototype, device=None):
    prototype = _prototype_set(prototype, device=device)
    return F.normalize(prototype.mean(dim=0), p=2, dim=0)


def _build_adaptive_subprototypes(features, max_k=3, min_cluster_size=8, iterations=10):
    features = F.normalize(features, p=2, dim=1)
    sample_count = features.shape[0]
    if sample_count == 0:
        return None

    k = min(int(max_k), max(1, sample_count // max(1, int(min_cluster_size))))
    if k <= 1:
        return F.normalize(features.mean(dim=0, keepdim=True), p=2, dim=1)

    init_indices = torch.linspace(0, sample_count - 1, steps=k).long()
    centers = features[init_indices].clone()
    for _ in range(int(iterations)):
        assignment = torch.matmul(features, centers.T).argmax(dim=1)
        updated_centers = []
        for cluster_id in range(k):
            cluster_features = features[assignment == cluster_id]
            if cluster_features.numel() == 0:
                updated_centers.append(centers[cluster_id])
            else:
                updated_centers.append(cluster_features.mean(dim=0))
        centers = F.normalize(torch.stack(updated_centers, dim=0), p=2, dim=1)
    return centers
@torch.no_grad()
def update_prototype_bank(
        model: torch.nn.Module,
        new_classes: list,
        full_train_gt: np.ndarray,
        img1: np.ndarray,
        img2: np.ndarray,
        hyperparams: dict,
        prototype_bank: dict
):
    """
    模态感知加权更新原型库的函数。
    原型严格定义在由 Backbone 输出的通用特征空间中。
    """
    print("正在更新原型库 (使用模态感知加权方法)...")
    device = hyperparams.get("device", torch.device("cpu"))

    # 1. 确保模型处于评估模式
    model.to(device)
    model.eval()

    # 2. 遍历当前任务的所有新类别
    for cls in tqdm(new_classes, desc="正在为新类别生成加权原型"):
        # a. 为当前类别创建数据加载器。
        cls_gt = np.zeros_like(full_train_gt)
        cls_gt[full_train_gt == cls] = cls
        cls_dataset = MultiModalX(img1, img2, cls_gt, **hyperparams)

        if len(cls_dataset) == 0:
            print(f"警告：类别 {cls} 没有找到样本，无法创建原型。")
            continue

        cls_loader = torch.utils.data.DataLoader(
            cls_dataset, batch_size=hyperparams['batch_size'], shuffle=False
        )

        # b. 收集该类别所有样本的全套特征 (来自Backbone)
        all_hsi_features = []
        all_lidar_features = []
        all_fused_features = []
        all_gate_weights = []

        for hsi_batch, lidar_batch, _ in cls_loader:
            hsi_batch, lidar_batch = hsi_batch.to(device), lidar_batch.to(device)

            f_hsi, f_lidar, f_fused, f_gate = model.forward_features(
                hsi_batch, lidar_batch, return_gate=True
            )

            all_hsi_features.append(f_hsi.cpu())
            all_lidar_features.append(f_lidar.cpu())
            all_fused_features.append(f_fused.cpu())  # 这是初步融合的特征
            all_gate_weights.append(f_gate.cpu())

        if not all_fused_features: continue

        # 拼接成大张量
        all_hsi_features = torch.cat(all_hsi_features)
        all_lidar_features = torch.cat(all_lidar_features)
        all_fused_features = torch.cat(all_fused_features)
        all_gate_weights = torch.cat(all_gate_weights)

        # --- c. 计算类别级的模态权重 ---
        class_avg_gate = all_gate_weights.mean(dim=0)

        # --- d. 计算样本级的质量权重 ---
        preliminary_prototype = all_fused_features.mean(dim=0)
        similarities = F.cosine_similarity(all_fused_features, preliminary_prototype.unsqueeze(0))
        temperature = 0.1  # 这是一个超参数，值越小，分布越“尖锐”
        sample_quality_weights = F.softmax(similarities / temperature, dim=0)


        # --- e. 计算双重加权的【通用特征空间原型】 ---
        # i. 计算高质量样本的单模态特征加权平均
        weighted_avg_hsi = torch.sum(all_hsi_features * sample_quality_weights.unsqueeze(1), dim=0)
        weighted_avg_lidar = torch.sum(all_lidar_features * sample_quality_weights.unsqueeze(1), dim=0)

        # ii. 使用类别级的模态权重来融合这两个高质量的单模态特征
        #     复用 GatedFusion 的计算逻辑
        final_prototype = (class_avg_gate * weighted_avg_hsi) + ((1 - class_avg_gate) * weighted_avg_lidar)
        prototype_bank[cls] = F.normalize(final_prototype.cpu(), p=2, dim=0)

    print(f"原型库更新完毕，当前总共包含 {len(prototype_bank)} 个类别。")
    # 恢复模型到训练模式
    model.train()
    return prototype_bank


@torch.no_grad()
def update_expert_prototype_bank(
        model: torch.nn.Module,
        expert_forest,
        new_classes: list,
        full_train_gt: np.ndarray,
        img1: np.ndarray,
        img2: np.ndarray,
        hyperparams: dict,
        expert_prototype_bank: dict
):
    """
    Update class prototypes in the path-fused adapter embedding space.

    The regular prototype_bank is kept in the frozen backbone fused space for
    expert routing. This bank is used for final classification, so it lives in
    the same space as the path-fused expert adapter output.
    """
    print("Updating expert path prototypes for final classification...")
    device = hyperparams.get("device", torch.device("cpu"))
    model.to(device)
    model.eval()

    for cls in tqdm(new_classes, desc="Generating expert path prototypes"):
        cls_gt = np.zeros_like(full_train_gt)
        cls_gt[full_train_gt == cls] = cls
        cls_dataset = MultiModalX(img1, img2, cls_gt, **hyperparams)

        if len(cls_dataset) == 0:
            print(f"Warning: class {cls} has no training samples for expert prototype.")
            continue

        cls_loader = torch.utils.data.DataLoader(
            cls_dataset,
            batch_size=hyperparams['batch_size'],
            shuffle=False
        )

        class_embeddings = []
        for hsi_batch, lidar_batch, _ in cls_loader:
            hsi_batch, lidar_batch = hsi_batch.to(device), lidar_batch.to(device)
            fused_features, all_embeddings = model(hsi_batch, lidar_batch)
            path_adapter_indices, path_weights = expert_forest.path_adapter_weights_for_class(
                fused_features,
                cls,
            )
            path_embeddings = torch.stack(
                [all_embeddings[adapter_idx] for adapter_idx in path_adapter_indices],
                dim=1,
            )
            fused_path_embedding = torch.sum(path_embeddings * path_weights.unsqueeze(-1), dim=1)
            class_embeddings.append(fused_path_embedding.cpu())

        if class_embeddings:
            class_embeddings = torch.cat(class_embeddings, dim=0)
            subprototypes = _build_adaptive_subprototypes(
                class_embeddings,
                max_k=hyperparams.get("expert_prototype_max_k", 3),
                min_cluster_size=hyperparams.get("expert_prototype_min_cluster_size", 8),
                iterations=hyperparams.get("expert_prototype_kmeans_iter", 10),
            )
            if subprototypes is not None:
                if subprototypes.shape[0] == 1:
                    expert_prototype_bank[int(cls)] = subprototypes[0].cpu()
                else:
                    expert_prototype_bank[int(cls)] = subprototypes.cpu()
                print(f"  Class {int(cls)} path prototypes: {subprototypes.shape[0]}")

    print(f"Expert prototype bank updated with {len(expert_prototype_bank)} classes.")
    model.train()
    return expert_prototype_bank


@torch.no_grad()
def refresh_classifier_with_prototypes(
        model: torch.nn.Module,
        class_ids: list,
        expert_prototype_bank: dict,
        hyperparams: dict,
):
    """
    Dataset-agnostic classifier self-repair using class prototypes.

    This is not sample replay. It checks each class prototype against all
    classifier weights. If the prototype is closer to another class weight than
    to its own weight, only that class weight is pulled toward its prototype.
    The pull strength is computed from the violation size, so old and new
    classes are treated by the same rule.
    """
    if not hyperparams.get("prototype_classifier_refresh", True):
        return {}
    if not hasattr(model, "classifier_matrix"):
        return {}

    available_classes = [
        int(c) for c in class_ids
        if int(c) in expert_prototype_bank and str(int(c)) in model.classifier_weights
    ]
    if len(available_classes) <= 1:
        return {}

    device = hyperparams.get("device", torch.device("cpu"))
    model.to(device)
    model.eval()

    prototypes = torch.stack([
        _prototype_center(expert_prototype_bank[int(c)], device=device)
        for c in available_classes
    ], dim=0)
    classifier_weights = F.normalize(model.classifier_matrix(available_classes).to(device), p=2, dim=1)
    cosine_scores = prototypes @ classifier_weights.T

    margin = float(hyperparams.get("prototype_classifier_refresh_margin", 0.03))
    scale = float(hyperparams.get("prototype_classifier_refresh_scale", 0.25))
    max_alpha = float(hyperparams.get("prototype_classifier_refresh_max_alpha", 0.5))

    refresh_report = {}
    for row, class_id in enumerate(available_classes):
        self_score = cosine_scores[row, row]
        mask = torch.ones(cosine_scores.shape[1], dtype=torch.bool, device=device)
        mask[row] = False
        max_other = cosine_scores[row, mask].max()
        violation = torch.relu(max_other - self_score + margin)
        alpha = torch.clamp(violation / max(scale, 1e-6), min=0.0, max=max_alpha)
        alpha_value = float(alpha.detach().cpu())
        if alpha_value <= 1e-6:
            continue

        key = str(int(class_id))
        current_weight = F.normalize(model.classifier_weights[key].data.to(device), p=2, dim=0)
        prototype_weight = prototypes[row]
        refreshed_weight = F.normalize(
            (1.0 - alpha_value) * current_weight + alpha_value * prototype_weight,
            p=2,
            dim=0,
        )
        model.classifier_weights[key].data.copy_(refreshed_weight)
        refresh_report[int(class_id)] = round(alpha_value, 4)

    if refresh_report:
        print(f"Prototype classifier auto-refresh: {refresh_report}")
    model.train()
    return refresh_report


@torch.no_grad()
def update_classifier_logit_biases(
        model: torch.nn.Module,
        class_ids: list,
        expert_prototype_bank: dict,
        hyperparams: dict,
):
    """
    Prototype self-check calibration for rehearsal-free global classification.

    If a class prototype cannot beat other classifier weights, the class receives
    the smallest positive bias needed to make its own prototype win by a small
    margin. This stores only one scalar per class, not samples or features.
    """
    if not hasattr(model, "classifier_matrix"):
        return {}

    available_classes = [int(c) for c in class_ids if int(c) in expert_prototype_bank]
    if not available_classes:
        return {}

    device = hyperparams.get("device", torch.device("cpu"))
    model.to(device)
    model.eval()

    classifier_weights = model.classifier_matrix(available_classes).to(device)
    prototypes = torch.stack(
        [_prototype_center(expert_prototype_bank[int(c)], device=device) for c in available_classes],
        dim=0,
    )
    logits = model.logit_scale.exp().detach() * prototypes @ classifier_weights.T
    margin = float(hyperparams.get("auto_logit_margin", 0.05))
    penalty_strength = float(hyperparams.get("auto_logit_steal_penalty", 0.5))

    positive_biases = {}
    steal_penalties = {int(c): 0.0 for c in available_classes}
    for row, class_id in enumerate(available_classes):
        self_score = logits[row, row]
        if logits.shape[1] == 1:
            needed = torch.tensor(0.0, device=device)
        else:
            mask = torch.ones(logits.shape[1], dtype=torch.bool, device=device)
            mask[row] = False
            other_logits = logits[row, mask]
            max_other = other_logits.max()
            needed = torch.relu(max_other - self_score + margin)
            other_cols = torch.arange(logits.shape[1], device=device)[mask]
            violations = torch.relu(other_logits - self_score + margin)
            for local_col, violation in zip(other_cols.tolist(), violations.detach().cpu().tolist()):
                thief_class = int(available_classes[local_col])
                steal_penalties[thief_class] = max(steal_penalties[thief_class], float(violation))
        positive_biases[int(class_id)] = float(needed.detach().cpu())

    biases = {}
    for class_id in available_classes:
        biases[int(class_id)] = (
            positive_biases.get(int(class_id), 0.0)
            - penalty_strength * steal_penalties.get(int(class_id), 0.0)
        )
    if biases:
        mean_bias = sum(biases.values()) / len(biases)
        biases = {class_id: value - mean_bias for class_id, value in biases.items()}

    model.classifier_logit_biases = biases
    nonzero = {k: round(v, 4) for k, v in biases.items() if abs(v) > 1e-6}
    print(f"Auto classifier logit calibration biases: {nonzero}")
    model.train()
    return biases

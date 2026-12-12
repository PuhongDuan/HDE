# -*- coding: utf-8 -*-
# Torch
import copy
import json
import random
import time

import cv2
import torch.nn as nn
import torch
import torch.optim as optim

# utils
import os
import datetime
import numpy as np
import joblib
from einops import rearrange
from torch.cuda import device
from tornado.process import task_id

from tqdm import tqdm

from datasets import MultiModalX
from model.CLIP_Pro import MultiModalCLIP
from utils import grouper, sliding_window, count_sliding_window, camel_to_snake, metrics
from model.S2ENet import S2ENet
from losses import Cross_fusion_CNN_Loss, EndNet_Loss
import torch.nn.functional as F
import scipy.io as sio


def _prototype_set(prototype, device=None):
    prototype = prototype.to(device) if device is not None else prototype
    if prototype.dim() == 1:
        prototype = prototype.unsqueeze(0)
    return F.normalize(prototype, p=2, dim=-1)


def _prototype_center(prototype, device=None):
    prototype = _prototype_set(prototype, device=device)
    return F.normalize(prototype.mean(dim=0), p=2, dim=0)


def _max_similarity_to_prototypes(embedding, prototype, logit_scale):
    prototypes = _prototype_set(prototype, device=embedding.device)
    scores = torch.matmul(embedding, prototypes.T)
    max_scores, _ = torch.max(scores, dim=1)
    return logit_scale * max_scores


def get_model(name, **kwargs):
    """
    Instantiate and obtain a model with adequate hyperparameters

    Args:
        name: string of the model name
        kwargs: hyperparameters
    Returns:
        model: PyTorch network
        optimizer: PyTorch optimizer
        criterion: PyTorch loss Function
        kwargs: hyperparameters with sane defaults
    """
    device = kwargs.setdefault("device", torch.device("cpu"))
    n_classes = kwargs["n_classes"]
    (n_bands, n_bands2) = kwargs["n_bands"]
    weights = torch.ones(n_classes)
    weights[torch.LongTensor(kwargs["ignored_labels"])] = 0.0
    weights = weights.to(device)
    weights = kwargs.setdefault("weights", weights)

    if name == "CLIP_Pro":
        kwargs.setdefault("patch_size", 7)
        center_pixel = True
        model = MultiModalCLIP(
            num_tasks = kwargs['num_tasks'],
            image_size=kwargs["patch_size"] ,
            hsi_channels = n_bands,
            lidar_channels=n_bands2,
            vit_dim=kwargs.get('vit_dim', 128) if kwargs.get('dataset', '').startswith('Dizhi') else 128,
            vit_depth=kwargs.get('vit_depth', 4) if kwargs.get('dataset', '').startswith('Dizhi') else 4,
            vit_heads=kwargs.get('vit_heads', 8) if kwargs.get('dataset', '').startswith('Dizhi') else 8,
            mlp_dim=kwargs.get('vit_mlp_dim', 128) if kwargs.get('dataset', '').startswith('Dizhi') else 128,
            final_embedding_dim=kwargs.get('embedding_dim', 512) if kwargs.get('dataset', '').startswith('Dizhi') else 512,
            adapter_bottleneck_dim=64,
            dropout=0.1
        )
        lr = kwargs.setdefault("lr", 1e-4)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        kwargs.setdefault("epoch", 300)
        kwargs.setdefault("batch_size", 64)

    elif name == "S2ENet":
        kwargs.setdefault("patch_size", 7)
        center_pixel = True
        model = S2ENet(n_bands, n_bands2, n_classes, kwargs["patch_size"])
        lr = kwargs.setdefault("lr", 0.001)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss(weight=kwargs["weights"])
        kwargs.setdefault("epoch", 128)
        kwargs.setdefault("batch_size", 64)
    else:
        raise KeyError("{} model is unknown.".format(name))

    model = model.to(device)
    epoch = kwargs.setdefault("epoch", 100)
    kwargs.setdefault(
        "scheduler",
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch),
    )
    kwargs.setdefault("batch_size", 64)
    kwargs.setdefault("supervision", "full")
    kwargs.setdefault("flip_augmentation", False)
    kwargs.setdefault("radiation_augmentation", False)
    kwargs.setdefault("mixture_augmentation", False)
    kwargs["center_pixel"] = center_pixel
    return model, optimizer, criterion, kwargs


def train(
    net,
    optimizer,
    criterion,
    data_loader,
    epoch,
    current_text_features, #当前批次的文本特征
    current_seen_indices, # 当前所有看到的类别索引
    task_id,
    hyperparams,
    scheduler=None,
    display_iter=100,
    device=torch.device("cpu"),
    display=None,
    supervision="full",
):

    if criterion is None:
        raise Exception("Missing criterion. You must specify a loss function.")


    # 假设current_seen_indices: [1, 2, 8, 15]
    # enumerate([1, 2, 8, 15]) 会产生 (0, 1), (1, 2), (2, 8), (3, 15)。
    # new_idx 对应 0, 1, 2, 3 (局部相对索引)。
    # original_idx 对应 1, 2, 8, 15 (全局固定标签)。
    # 生成的 target_mapping：
    # {
    #     1: 0,  # 全局标签'1' -> 翻译成 局部索引'0'
    #     2: 1,  # 全局标签'2' -> 翻译成 局部索引'1'
    #     8: 2,  # 全局标签'8' -> 翻译成 局部索引'2'
    #     15: 3  # 全局标签'15'-> 翻译成 局部索引'3'
    # }
    # 把标签映射到原始的序号
    target_mapping = {original_idx: new_idx for new_idx, original_idx in enumerate(current_seen_indices)}

    net.to(device)

    losses = np.zeros(1000000)
    mean_losses = np.zeros(100000000)
    iter_ = 1
    loss_win = None, None


    for e in tqdm(range(1, epoch + 1), desc="Training the network"):
        # Set the network to training mode
        net.train()
        avg_loss = 0.0
        avg_loss_clip = 0.0


        # Run the training loop for one epoch
        for batch_idx, (data, data2, target) in tqdm(
            enumerate(data_loader), total=len(data_loader)
        ):
            # Load the data into the GPU if required
            data, data2, target = data.to(device), data2.to(device), target.to(device)

            optimizer.zero_grad()
            if supervision == "full":
                # 1. 新模型前向传播
                original_logits, _ = net(data, data2)
                remapped_target = torch.tensor(
                    [target_mapping[l.item()] for l in target],
                    device=device, dtype=torch.long
                )
                loss_clip = criterion(original_logits, remapped_target)

                total_loss = loss_clip

            elif supervision == "semi":
                outs = net(data, data2)
                output, rec = outs
                total_loss = criterion[0](output, target) + net.aux_loss_weight * criterion[1](rec, data)
            else:
                raise ValueError(
                    'supervision mode "{}" is unknown.'.format(supervision)
                )
            total_loss.backward()
            optimizer.step()

            avg_loss += total_loss.item()
            avg_loss_clip += loss_clip.item()
            # avg_loss_pull += loss_pull.item()

            losses[iter_] = total_loss.item()
            mean_losses[iter_] = np.mean(losses[max(0, iter_ - 100) : iter_ + 1])

            if display_iter and iter_ % display_iter == 0:
                string = "Train (epoch {}/{}) [{}/{} ({:.0f}%)]\tLoss: {:.6f}"
                string = string.format(
                    e,
                    epoch,
                    batch_idx * len(data),
                    len(data) * len(data_loader),
                    100.0 * batch_idx / len(data_loader),
                    mean_losses[iter_],
                )
                update = None if loss_win is None else "append"
                loss_win = display.line(
                    X=np.arange(iter_ - display_iter, iter_),
                    Y=mean_losses[iter_ - display_iter : iter_],
                    win=loss_win,
                    update=update,
                    opts={
                        "title": "Training loss",
                        "xlabel": "Iterations",
                        "ylabel": "Loss",
                    },
                )
                tqdm.write(string)
            iter_ += 1
            del (data, target, total_loss)

        # Update the scheduler
        avg_loss /= len(data_loader)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # 让 ReduceLROnPlateau 监测训练损失
                scheduler.step(avg_loss)
            else:
                # 其他 scheduler 直接 step
                scheduler.step()

def train_with_distillation(
        model,  # 当前正在训练的主模型
        old_model,  # 上一任务结束时冻结的“导师”模型 (可能为None)
        optimizer,
        criterion,
        data_loader,
        epoch,
        current_text_features,
        current_seen_indices,
        task_id,
        hyperparams,
        prototype_bank,
        scheduler=None,
        display=None
):
    """
    双重蒸馏方案
    一个统一的训练函数，用于动态微调Backbone和所有已见的Adapters。
    融合了四种损失：
    1. CLIP损失 (硬路由路径，学习新知识)
    2. 边界分离损失 (推开新旧类别)
    3. Backbone知识蒸馏损失 (稳定通用特征空间)
    4. 旧Adapter稳定性损失 (稳定旧任务的专属知识)
    """
    device = hyperparams['device']

    # --- 1. 准备超参数和资源 ---
    lambda_distill = hyperparams.get("lambda_distill", 0.4)  # Backbone蒸馏权重
    lambda_sep = hyperparams.get("lambda_sep", 0.0)
    lambda_adapter_stability = hyperparams.get("lambda_adapter_stability", 0.0)  # Adapter稳定性权重
    lambda_gate = hyperparams.get("lambda_gate", 0.1)
    lambda_proto_anchor = hyperparams.get("lambda_proto_anchor", 0.2)
    lambda_adapter_proto_anchor = hyperparams.get("lambda_adapter_proto_anchor", 0.1)

    # a. 将资源移动到设备
    model.to(device)
    current_text_features = current_text_features.to(device)
    if old_model:
        old_model.to(device).eval()

    # b. 准备标签映射
    target_mapping = {original_idx: new_idx for new_idx, original_idx in enumerate(current_seen_indices)}

    # c. 准备边界分离损失所需的原型
    old_classes_in_task = [c for c in current_seen_indices if c not in hyperparams['task_definitions'][task_id]]
    old_prototypes_tensor = None
    if task_id > 1 and len(old_classes_in_task) > 0 and prototype_bank:
        old_prototypes = [prototype_bank[c].to(device) for c in old_classes_in_task if c in prototype_bank]
        if old_prototypes:
            old_prototypes_tensor = torch.stack(old_prototypes).t()

    # d. 准备蒸馏所需的旧类别列表
    old_classes_for_distill = []
    if task_id > 1:
        for i in range(1, task_id):
            old_classes_for_distill.extend(hyperparams['task_definitions'][i])

    # --- 2. 开始 Epoch 循环 ---
    for e in tqdm(range(1, epoch + 1), desc=f"双重蒸馏训练任务 {task_id}"):

        # a. 设置模型训练模式。
        model.train()
        if hyperparams.get("freeze_shared_extractor", False):
            for module_name in [
                "dimen_redu_hsi",
                "dimen_redu_lidar",
                "backbone",
                "gated_fusion",
                "CrossAttentionFusion",
            ]:
                if hasattr(model, module_name):
                    getattr(model, module_name).eval()

        # b. 初始化日志变量
        avg_loss_total, avg_loss_clip, avg_loss_sep, avg_loss_dist, avg_loss_adapter = 0.0, 0.0, 0.0, 0.0, 0.0
        avg_loss_gate = 0.0

        # --- 3. 开始 Batch 循环 ---
        for batch_idx, (hsi_batch, lidar_batch, target_batch) in enumerate(data_loader):
            hsi_batch, lidar_batch, target_batch = hsi_batch.to(device), lidar_batch.to(device), target_batch.to(device)
            optimizer.zero_grad()

            # --- a. 特征提取 (Backbone是可训练的) ---
            _,_,fused_features, gate_weights_current_all = model.forward_features(hsi_batch, lidar_batch,return_gate=True)

            # --- b. 计算主分类损失 (CLIP Loss) ---
            #    特征通过【当前新任务】的Adapter
            adapter_index = hyperparams.get("current_adapter_index", task_id - 1)
            image_embedding = model.adapters[int(adapter_index)](fused_features)
            image_embedding_norm = F.normalize(image_embedding, p=2, dim=1)
            if hyperparams.get("use_expert_classifier", False) and hasattr(model, "classifier_matrix"):
                classifier_weights = model.classifier_matrix(current_seen_indices).to(device)
                output_logits = model.logit_scale.exp() * image_embedding_norm @ classifier_weights.T
            else:
                output_logits = model.logit_scale.exp() * image_embedding_norm @ current_text_features.T
            remapped_target = torch.tensor(
                [target_mapping[l.item()] for l in target_batch],
                device=device, dtype=torch.long
            )
            loss_clip = criterion(output_logits, remapped_target)

            loss_proto_anchor = torch.tensor(0.0, device=device)
            expert_prototype_bank = hyperparams.get("expert_prototype_bank", {})
            if (
                    task_id > 1
                    and lambda_proto_anchor > 0
                    and hyperparams.get("use_expert_classifier", False)
                    and hasattr(model, "classifier_matrix")
                    and expert_prototype_bank
            ):
                anchor_classes = [
                    c for c in old_classes_in_task
                    if c in expert_prototype_bank and str(int(c)) in model.classifier_weights
                ]
                if anchor_classes:
                    anchor_embeddings = torch.stack([
                        _prototype_center(expert_prototype_bank[int(c)], device=device)
                        for c in anchor_classes
                    ], dim=0)
                    anchor_classifier_weights = model.classifier_matrix(current_seen_indices).to(device)
                    anchor_logits = model.logit_scale.exp() * anchor_embeddings @ anchor_classifier_weights.T
                    anchor_targets = torch.tensor(
                        [target_mapping[int(c)] for c in anchor_classes],
                        device=device,
                        dtype=torch.long,
                    )
                    loss_proto_anchor = criterion(anchor_logits, anchor_targets)

            loss_adapter_proto_anchor = torch.tensor(0.0, device=device)
            if (
                    task_id > 1
                    and lambda_adapter_proto_anchor > 0
                    and hyperparams.get("use_expert_classifier", False)
                    and hasattr(model, "classifier_matrix")
                    and prototype_bank
            ):
                adapter_anchor_classes = [
                    c for c in old_classes_in_task
                    if c in prototype_bank and str(int(c)) in model.classifier_weights
                ]
                if adapter_anchor_classes:
                    adapter_anchor_features = torch.stack([
                        prototype_bank[int(c)].to(device)
                        for c in adapter_anchor_classes
                    ], dim=0)
                    adapter_anchor_embedding = model.adapters[int(adapter_index)](adapter_anchor_features)
                    adapter_anchor_embedding = F.normalize(adapter_anchor_embedding, p=2, dim=1)
                    adapter_anchor_classifier_weights = model.classifier_matrix(current_seen_indices).to(device)
                    adapter_anchor_logits = model.logit_scale.exp() * adapter_anchor_embedding @ adapter_anchor_classifier_weights.T
                    adapter_anchor_targets = torch.tensor(
                        [target_mapping[int(c)] for c in adapter_anchor_classes],
                        device=device,
                        dtype=torch.long,
                    )
                    loss_adapter_proto_anchor = criterion(adapter_anchor_logits, adapter_anchor_targets)

            # --- c. 计算边界分离损失 ---
            loss_sep = torch.tensor(0.0, device=device)
            if old_prototypes_tensor is not None and lambda_sep > 0:
                new_classes_in_task = hyperparams['task_definitions'][task_id]
                new_classes_tensor = torch.tensor(new_classes_in_task, device=device)
                new_samples_mask = torch.isin(target_batch, new_classes_tensor)
                if new_samples_mask.any():
                    new_samples_features_norm = F.normalize(fused_features[new_samples_mask], p=2, dim=1)
                    sim_to_old_prototypes = torch.matmul(new_samples_features_norm, old_prototypes_tensor)
                    loss_sep = torch.mean(torch.relu(sim_to_old_prototypes))


            # --- d. 【显式双重蒸馏】 ---
            loss_dist = torch.tensor(0.0, device=device)
            # 初始化门控蒸馏损失
            loss_gate_distill = torch.tensor(0.0, device=device)
            if task_id > 1 and old_model is not None:
                replay_mask = torch.isin(target_batch, torch.tensor(old_classes_for_distill, device=device))
                if replay_mask.any():
                    # 提取当前模型的特征和门控
                    replay_features_current = fused_features[replay_mask]
                    # 提取当前模型为回放样本生成的门控权重
                    replay_gate_weights_current = gate_weights_current_all[replay_mask]

                    # 提取导师模型的特征和门控
                    with torch.no_grad():
                        replay_hsi = hsi_batch[replay_mask]
                        replay_lidar = lidar_batch[replay_mask]
                        # 从导师模型获取特征和门控权重
                        _,_,replay_features_teacher, replay_gate_weights_teacher = old_model.forward_features(
                            replay_hsi, replay_lidar, return_gate=True
                        )

                    # i. 计算【Backbone特征蒸馏损失】
                    if lambda_distill > 0:
                        loss_dist = F.cosine_embedding_loss(
                            replay_features_current,
                            replay_features_teacher.detach(),
                            torch.ones(replay_features_current.shape[0], device=device)
                        )
                    # ii. 计算【GatedFusion门控权重蒸馏损失】
                    if lambda_gate > 0:


                        # 使用均方误差损失(MSE)来约束两个门控权重向量尽可能一致
                        loss_gate_distill = F.mse_loss(
                            replay_gate_weights_current,
                            replay_gate_weights_teacher.detach()
                        )

            # --- e. 计算最终的总损失 ---
            # 在总损失中加入新的门控蒸馏损失
            total_loss = loss_clip + \
                         lambda_proto_anchor * loss_proto_anchor + \
                         lambda_adapter_proto_anchor * loss_adapter_proto_anchor + \
                         lambda_distill * loss_dist + \
                         lambda_gate * loss_gate_distill

            # --- 4. 统一反向传播 ---
            total_loss.backward()
            optimizer.step()

            # --- 5. 日志记录 ---
            avg_loss_total += total_loss.item()
            avg_loss_clip += loss_clip.item()
            avg_loss_sep += loss_sep.item()
            avg_loss_dist += loss_dist.item()
            avg_loss_adapter += (loss_proto_anchor.item() + loss_adapter_proto_anchor.item())
            # avg_loss_adapter += loss_adapter_stability.item() if isinstance(loss_adapter_stability,
            #                                                                 torch.Tensor) else loss_adapter_stability

        # --- Epoch 结束 ---
        if scheduler: scheduler.step()

        num_batches = len(data_loader)
        print(f"  Epoch {e}/{epoch}, Avg Losses -> Total: {avg_loss_total / num_batches:.4f} | "
              f"CLIP: {avg_loss_clip / num_batches:.4f} | Sep: {avg_loss_sep / num_batches:.4f} | "
              f"Distill(B): {avg_loss_dist / num_batches:.4f} | ProtoAnchor: {avg_loss_adapter / num_batches:.4f}")


def find_task_id_for_class(class_label, task_definitions):
    """
    根据全局类别标签，查找它属于哪个任务ID。
    """
    for task_id, classes_in_task in task_definitions.items():
        if class_label in classes_in_task:
            return task_id
    # 如果找不到，这通常是一个错误，说明类别定义有问题
    raise ValueError(f"类别 {class_label} 在 TASK_DEFINITIONS 中未定义！")


def train_path_classifier_calibration(
        model,
        data_loader,
        current_seen_indices,
        trainable_classes,
        hyperparams,
        criterion,
        epoch=None,
):
    """
    Calibrate new class classifier weights with the exact path-fusion logits used at inference.

    No old samples are used. Old classifier weights and all adapters are frozen; current-task
    samples compete against all seen class weights, which improves new/old and sibling-expert
    calibration after isolated expert training.
    """
    if int(hyperparams.get("classifier_calibration_epoch", 0)) <= 0:
        print("Path classifier calibration skipped; prototype head is used for inference.")
        return

    expert_forest = hyperparams.get("expert_forest", None)
    if expert_forest is None or not hyperparams.get("use_expert_classifier", False):
        return

    device = hyperparams.get("device", torch.device("cpu"))
    model.to(device)
    model.eval()

    for adapter in model.adapters:
        adapter.requires_grad_(False)
    for classifier_param in model.classifier_weights.values():
        classifier_param.requires_grad_(False)
    for cls in trainable_classes:
        key = str(int(cls))
        if key in model.classifier_weights:
            model.classifier_weights[key].requires_grad_(True)

    params = [model.classifier_weights[str(int(cls))] for cls in trainable_classes if str(int(cls)) in model.classifier_weights]
    if not params:
        return

    cal_epoch = int(epoch or hyperparams.get("classifier_calibration_epoch", max(5, hyperparams.get("epoch", 100) // 30)))
    calibration_anchor_weight = float(hyperparams.get("classifier_calibration_anchor_weight", 1.0))
    optimizer = torch.optim.AdamW([
        {"params": params, "lr": hyperparams["lr_prompt"] * 0.2},
    ])
    target_mapping = {original_idx: new_idx for new_idx, original_idx in enumerate(current_seen_indices)}
    expert_prototype_bank = hyperparams.get("expert_prototype_bank", {})
    old_anchor_classes = [
        int(c) for c in current_seen_indices
        if int(c) not in [int(x) for x in trainable_classes]
        and int(c) in expert_prototype_bank
        and str(int(c)) in model.classifier_weights
    ]
    anchor_embeddings = None
    anchor_targets = None
    if old_anchor_classes:
        anchor_embeddings = torch.stack([
            _prototype_center(expert_prototype_bank[int(c)], device=device)
            for c in old_anchor_classes
        ], dim=0)
        anchor_targets = torch.tensor(
            [target_mapping[int(c)] for c in old_anchor_classes],
            device=device,
            dtype=torch.long,
        )

    for e in tqdm(range(1, cal_epoch + 1), desc="Path classifier calibration"):
        avg_loss = 0.0
        for hsi_batch, lidar_batch, target_batch in data_loader:
            hsi_batch = hsi_batch.to(device)
            lidar_batch = lidar_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad()

            fused_features, all_embeddings = model(hsi_batch, lidar_batch)
            logits_per_class = []
            for class_id in current_seen_indices:
                path_adapter_indices, path_weights = expert_forest.path_adapter_weights_for_class(
                    fused_features,
                    class_id,
                )
                path_embeddings = torch.stack(
                    [all_embeddings[adapter_idx].detach() for adapter_idx in path_adapter_indices],
                    dim=1,
                )
                fused_path_embedding = torch.sum(path_embeddings * path_weights.unsqueeze(-1), dim=1)
                class_embedding = F.normalize(fused_path_embedding, p=2, dim=-1)
                class_target = F.normalize(
                    model.classifier_weights[str(int(class_id))].to(device),
                    p=2,
                    dim=-1,
                )
                class_logit = model.logit_scale.exp() * torch.sum(
                    class_embedding * class_target.unsqueeze(0),
                    dim=1,
                )
                logits_per_class.append(class_logit.unsqueeze(1))
            output_logits = torch.cat(logits_per_class, dim=1)
            remapped_target = torch.tensor(
                [target_mapping[int(label.item())] for label in target_batch],
                device=device,
                dtype=torch.long,
            )
            loss = criterion(output_logits, remapped_target)
            if anchor_embeddings is not None and calibration_anchor_weight > 0:
                anchor_classifier_weights = model.classifier_matrix(current_seen_indices).to(device)
                anchor_logits = model.logit_scale.exp().detach() * anchor_embeddings @ anchor_classifier_weights.T
                loss = loss + calibration_anchor_weight * criterion(anchor_logits, anchor_targets)
            loss.backward()
            optimizer.step()
            avg_loss += loss.item()
        print(f"  Calibration Epoch {e}/{cal_epoch}, Loss: {avg_loss / max(1, len(data_loader)):.4f}")


def save_model(model, model_name, dataset_name, **kwargs):
    model_dir = "./checkpoints/" + model_name + "/" + dataset_name + "/"
    """
    Using strftime in case it triggers exceptions on windows 10 system
    """
    time_str = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    if not os.path.isdir(model_dir):
        os.makedirs(model_dir, exist_ok=True)
    if isinstance(model, torch.nn.Module):
        filename = time_str + "_epoch{epoch}_{metric:.2f}".format(
            **kwargs
        )
        tqdm.write("Saving neural network weights in {}".format(filename))
        torch.save(model.state_dict(), model_dir + filename + ".pth")
    else:
        filename = time_str
        tqdm.write("Saving model params in {}".format(filename))
        joblib.dump(model, model_dir + filename + ".pkl")


# # 前提示
@torch.no_grad()
def comprehensive_validation(net, data_loader, current_text_features, current_seen_indices, hyperparams):
    """
    调用 metrics 函数来完成全面验证。
    """
    net.eval()
    device = hyperparams["device"]
    n_classes = hyperparams["n_classes"]
    ignored_labels = hyperparams["ignored_labels"]

    current_text_features = current_text_features.to(device)

    all_targets_list = []
    all_predictions_list = []

    for data, data2, target in data_loader:
        target_flat = target.view(-1)
        data, data2 = data.to(device), data2.to(device)

        output_logits, _, _= net(data, data2, current_text_features)
        _, predicted_relative_indices = torch.max(output_logits.data, 1)

        predicted_global_labels = torch.tensor(
            [current_seen_indices[i] for i in predicted_relative_indices],
            device=device
        )

        all_targets_list.append(target_flat.cpu())
        all_predictions_list.append(predicted_global_labels.cpu())

    all_targets_np = torch.cat(all_targets_list).numpy()
    all_predictions_np = torch.cat(all_predictions_list).numpy()

    # 将从 1 开始的标签转换为 sklearn 使用的从 0 开始的索引。
    
    all_targets_zero_based = all_targets_np - 1
    all_predictions_zero_based = all_predictions_np - 1

    # 同样，ignored_labels 也要进行适配
    ignored_labels_zero_based = [l - 1 for l in ignored_labels]

    # 调用 metrics 计算评估指标
    results = metrics(
        prediction=all_predictions_zero_based,
        target=all_targets_zero_based,
        ignored_labels=ignored_labels_zero_based,
        n_classes=hyperparams.get('metric_n_classes', n_classes)
    )

    return results


@torch.no_grad()
def comprehensive_validation_pro_adapter(
        model: torch.nn.Module,
        data_loader: torch.utils.data.DataLoader,
        current_text_features: torch.Tensor,
        current_seen_indices: list,
        hyperparams: dict,
        prototype_bank: dict,
        num_active_tasks: int
):
    """
    G-Pro-Adapter完整的诊断验证函数。
    使用“先路由再处理”的协同注意力机制进行预测。
    """

    # 1. ==================== 准备工作 ====================
    device = hyperparams.get("device", torch.device("cpu"))
    n_classes = hyperparams.get("n_classes")
    ignored_labels = hyperparams.get("ignored_labels", [])

    model.eval()
    current_text_features = current_text_features.to(device)

    # 2. ==================== 准备原型张量和任务归属图 ====================
    try:
        active_prototypes = [prototype_bank[cls] for cls in current_seen_indices]
    except KeyError as e:
        raise KeyError(f"验证失败：原型库 prototype_bank 中缺失类别 {e} 的原型。")

    prototype_tensor = torch.stack(active_prototypes).to(device)

    proto_to_task_map = torch.zeros(len(current_seen_indices), dtype=torch.long, device=device)
    for i, cls in enumerate(current_seen_indices):
        for t_id, classes_in_task in hyperparams['task_definitions'].items():
            if cls in classes_in_task:
                proto_to_task_map[i] = t_id - 1
                break

    # 3. ==================== 初始化结果收集列表 ====================
    all_targets_list, all_predictions_list = [], []
    route_selection_counts = {}
    prediction_counts = {}

    # 4. ==================== 遍历验证数据加载器 ====================
    for hsi_batch, lidar_batch, target_batch in tqdm(data_loader, desc=f"正在验证 {num_active_tasks} 个任务"):
        hsi_batch, lidar_batch = hsi_batch.to(device), lidar_batch.to(device)

        # a. 获取通用特征和所有适配器的并行输出
        fused_features, all_embeddings = model(hsi_batch, lidar_batch)

        expert_forest = hyperparams.get("expert_forest", None)
        if expert_forest is not None:
            expert_prototype_bank = hyperparams.get("expert_prototype_bank", {})
            use_classifier = hyperparams.get("use_expert_classifier", False) and hasattr(model, "classifier_matrix")
            classifier_residual_weight = float(hyperparams.get("expert_classifier_inference_weight", 0.0))
            adapter_count = len(all_embeddings)
            route_weights = expert_forest.route_weights_over_adapters(
                fused_features,
                current_seen_indices,
                adapter_count,
            ).unsqueeze(1)
            final_logits_per_class = []
            for class_pos, class_id in enumerate(current_seen_indices):
                path_adapter_indices, path_weights = expert_forest.path_adapter_weights_for_class(
                    fused_features,
                    class_id,
                )
                path_embeddings = torch.stack(
                    [all_embeddings[adapter_idx] for adapter_idx in path_adapter_indices],
                    dim=1,
                )
                fused_path_embedding = torch.sum(path_embeddings * path_weights.unsqueeze(-1), dim=1)
                class_embedding = F.normalize(fused_path_embedding, p=2, dim=-1)
                if class_id in expert_prototype_bank:
                    class_logit = _max_similarity_to_prototypes(
                        class_embedding,
                        expert_prototype_bank[class_id],
                        model.logit_scale.exp(),
                    )
                    if (
                            classifier_residual_weight > 0
                            and use_classifier
                            and str(int(class_id)) in model.classifier_weights
                    ):
                        classifier_target = F.normalize(
                            model.classifier_weights[str(int(class_id))].to(device),
                            p=2,
                            dim=-1,
                        )
                        classifier_logit = model.logit_scale.exp() * torch.sum(
                            class_embedding * classifier_target.unsqueeze(0),
                            dim=1,
                        )
                        classifier_logit = classifier_logit + getattr(
                            model,
                            "classifier_logit_biases",
                            {},
                        ).get(int(class_id), 0.0)
                        class_logit = (
                            (1.0 - classifier_residual_weight) * class_logit
                            + classifier_residual_weight * classifier_logit
                        )
                else:
                    class_target = F.normalize(current_text_features[class_pos], p=2, dim=-1)
                    class_logit = model.logit_scale.exp() * torch.sum(
                        class_embedding * class_target.unsqueeze(0),
                        dim=1,
                    )
                final_logits_per_class.append(class_logit.unsqueeze(1))
            final_logits = torch.cat(final_logits_per_class, dim=1)
        else:
            # b. 协同注意力路由
            sim_f_P = torch.matmul(F.normalize(fused_features, p=2, dim=-1), prototype_tensor.T)

            task_scores = []
            for t_idx in range(num_active_tasks):
                task_mask = (proto_to_task_map == t_idx)
                if task_mask.any():
                    score, _ = torch.max(sim_f_P[:, task_mask], dim=1)
                else:
                    score = torch.full((fused_features.shape[0],), -1e9, device=device)
                task_scores.append(score.unsqueeze(1))

            task_scores_tensor = torch.cat(task_scores, dim=1)
            route_weights = F.softmax(task_scores_tensor, dim=1).unsqueeze(1)
            active_embeddings = all_embeddings[:num_active_tasks]
            stacked_embeddings = torch.stack(active_embeddings, dim=1)

            # c. 动态加权融合
            final_embedding = torch.bmm(route_weights, stacked_embeddings).squeeze(1)

            # d. 最终预测
            final_embedding_norm = F.normalize(final_embedding, p=2, dim=-1)
            final_logits = model.logit_scale.exp() * final_embedding_norm @ current_text_features.T

        _, predicted_relative_indices = torch.max(final_logits, dim=1)

        # e. 映射回全局标签
        predicted_global_labels = torch.tensor(
            [current_seen_indices[i] for i in predicted_relative_indices],
            device=device
        )

        selected_routes = torch.argmax(route_weights.squeeze(1), dim=1).detach().cpu().tolist()
        for gt_label, route_id in zip(target_batch.cpu().tolist(), selected_routes):
            route_selection_counts.setdefault(int(gt_label), {})
            route_selection_counts[int(gt_label)][int(route_id)] = (
                route_selection_counts[int(gt_label)].get(int(route_id), 0) + 1
            )
        for pred_label in predicted_global_labels.detach().cpu().tolist():
            prediction_counts[int(pred_label)] = prediction_counts.get(int(pred_label), 0) + 1

        # f. 收集结果
        all_targets_list.append(target_batch.cpu())
        all_predictions_list.append(predicted_global_labels.cpu())
    all_targets_np = torch.cat(all_targets_list).numpy()
    all_predictions_np = torch.cat(all_predictions_list).numpy()

    print("Route selection counts by ground-truth class:")
    for class_id in sorted(route_selection_counts):
        print(f"  Class {class_id}: {route_selection_counts[class_id]}")
    print(f"Prediction counts by class: {dict(sorted(prediction_counts.items()))}")

    # 将从 1 开始的标签转换为 sklearn 使用的从 0 开始的索引。
    
    all_targets_zero_based = all_targets_np - 1
    all_predictions_zero_based = all_predictions_np - 1

    # 同样，ignored_labels 也要进行适配
    ignored_labels_zero_based = [l - 1 for l in ignored_labels]

    # 调用 metrics 计算评估指标
    results = metrics(
        prediction=all_predictions_zero_based,
        target=all_targets_zero_based,
        ignored_labels=ignored_labels_zero_based,
        n_classes=hyperparams.get('metric_n_classes', n_classes)
    )

    return results


@torch.no_grad()
def test(
        net,
        img1,
        img2,
        hyperparams,
        all_text_features
):
    """
    在整幅图像上测试CLIP模型，并生成一张伪概率图。
    """
    net.eval()
    patch_size = hyperparams["patch_size"]
    batch_size, device = hyperparams["batch_size"], hyperparams["device"]
    # num_all_classes = hyperparams["n_classes"]

    # 根据当前任务标签确定类别数量。
    num_all_classes = all_text_features.shape[0]
    all_text_features = all_text_features.to(device)

    # 初始化一个概率图
    # 形状是 (H, W, num_all_classes)，用于存放每个像素属于各个类别的概率
    # 使用 float32 以存储概率值
    probability_map = np.zeros(img1.shape[:2] + (num_all_classes,), dtype=np.float32)

    # 使用计数图计算重叠区域的平均值
    count_map = np.zeros(img1.shape[:2], dtype=np.int32)

    kwargs = {"step": hyperparams["test_stride"], "window_size": (patch_size, patch_size)}

    iterations = count_sliding_window(img1, img2, **kwargs) // batch_size
    for batch in tqdm(
            grouper(batch_size, sliding_window(img1, img2, **kwargs)),
            total=iterations,
            desc="Generating probability map",
    ):
        # --- 数据准备 ---
        data = [b[0] for b in batch if b is not None]
        data2 = [b[1] for b in batch if b is not None]
        indices = [b[2:] for b in batch if b is not None]
        if not data: continue

        data = torch.from_numpy(np.copy(data).transpose(0, 3, 1, 2)).float().to(device)
        data2 = torch.from_numpy(np.copy(data2).transpose(0, 3, 1, 2)).float().to(device)

        # --- 模型推理和概率计算---
        
        output, _= net(data, data2, all_text_features)

        # 应用 Softmax 将相似度得分转换为伪概率分布
        # Softmax 会在最后一个维度（类别维度）上操作
        output_probabilities = F.softmax(output, dim=1)
        output_probabilities = output_probabilities.cpu().numpy()

        # --- 将批次的概率结果写回整张大图 ---
        for i, (x, y, w, h) in enumerate(indices):
            # 获取当前patch的概率向量
            prob_vector = output_probabilities[i]

            # 将这个概率向量累加到整张图对应的区域
            # 如果使用重叠的滑动窗口，这种累加-平均的方式更鲁棒
            probability_map[x: x + w, y: y + h] += prob_vector
            count_map[x: x + w, y: y + h] += 1

    # 对重叠区域进行平均
    # 避免除以零的错误
    count_map[count_map == 0] = 1
    # 广播机制：(H, W, C) / (H, W, 1)
    final_probabilities = probability_map / np.expand_dims(count_map, axis=-1)

    return final_probabilities


def mirror_padding(image: np.ndarray, patch_size: int) -> np.ndarray:
    """
    对图像进行镜像填充，以处理边界像素。
    """
    if patch_size % 2 == 0:
        raise ValueError("Patch size must be odd for center pixel strategy.")
    pad_width = patch_size // 2

    # 根据图像维度进行填充
    if image.ndim == 3:  # (H, W, C)
        padding = ((pad_width, pad_width), (pad_width, pad_width), (0, 0))
    elif image.ndim == 2:  # (H, W)
        padding = pad_width
    else:
        raise ValueError(f"Unsupported image dimension: {image.ndim}")

    return np.pad(image, padding, mode='reflect')


def _normalize_to_uint8(image: np.ndarray, lower_percentile: float = 2.0, upper_percentile: float = 98.0) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    finite_mask = np.isfinite(image)
    if not finite_mask.any():
        return np.zeros_like(image, dtype=np.uint8)
    valid = image[finite_mask]
    low = np.percentile(valid, lower_percentile)
    high = np.percentile(valid, upper_percentile)
    if high <= low:
        low = valid.min()
        high = valid.max()
    if high <= low:
        return np.zeros_like(image, dtype=np.uint8)
    stretched = (image - low) / (high - low)
    stretched = np.clip(stretched, 0.0, 1.0)
    stretched[~finite_mask] = 0.0
    return (stretched * 255.0).astype(np.uint8)


def save_input_visualizations(
        img1: np.ndarray,
        img2: np.ndarray,
        rgb_bands,
        dataset_name: str,
        base_save_dir: str = "./results",
):
    save_dir = os.path.join(base_save_dir, dataset_name, "input_visualizations")
    os.makedirs(save_dir, exist_ok=True)

    hsi = np.asarray(img1)
    if hsi.ndim != 3:
        raise ValueError(f"HSI image should be 3D, got shape {hsi.shape}")
    bands = [int(b) for b in rgb_bands]
    max_band = hsi.shape[2] - 1
    bands = [min(max(b, 0), max_band) for b in bands]
    hsi_rgb = hsi[:, :, bands]
    hsi_rgb_uint8 = np.stack(
        [_normalize_to_uint8(hsi_rgb[:, :, channel]) for channel in range(3)],
        axis=-1,
    )
    hsi_path = os.path.join(save_dir, f"{dataset_name}_hsi_pseudo_color.png")
    cv2.imwrite(hsi_path, hsi_rgb_uint8[..., ::-1])

    lidar = np.asarray(img2)
    if lidar.ndim == 3:
        if lidar.shape[2] == 1:
            lidar = lidar[:, :, 0]
        else:
            lidar = np.mean(lidar, axis=2)
    lidar_uint8 = _normalize_to_uint8(lidar)
    lidar_path = os.path.join(save_dir, f"{dataset_name}_lidar.png")
    cv2.imwrite(lidar_path, lidar_uint8)

    print(f"Input visualizations saved: {hsi_path}, {lidar_path}")
    return {"hsi_pseudo_color": hsi_path, "lidar": lidar_path}


# =========================================================================
# ---                      test_full_image 函数                     ---
# =========================================================================
@torch.no_grad()
def test_full_image(
        model,  # 训练后的 MultiModalCLIP 模型
        img1: np.ndarray,  # 完整的 HSI 图像 (H, W, C_hsi)
        img2: np.ndarray,  # 完整的 LiDAR 图像 (H, W) 或 (H, W, C_lidar)
        hyperparams: dict,
        all_text_features: torch.Tensor,  # 所有类别的分类目标特征, 形状 [N_total_classes, D_embed]
        all_class_labels: list,  # 所有类别【全局标签】的列表, e.g., [1, 2, ..., 16]
        prototype_bank: dict,  # 最终训练好的、包含所有类别原型的库
        num_active_tasks: int  # 已训练的增量任务数量
):
    """
    使用镜像填充、专家路由和中心像素聚合生成全图分类结果。
    """
    # 1. ==================== 准备工作 ====================
    print("开始全图推理 (带边界填充和中心像素策略)...")
    device = hyperparams['device']
    patch_size = hyperparams["patch_size"]
    batch_size = hyperparams["batch_size"]

    valid_mask = hyperparams.get('hsi_valid_mask')
    if hyperparams.get('dataset', '').startswith('Dizhi') and valid_mask is None:
        raise ValueError('Dizhi inference requires the saved RAW HSI validity mask')
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != img1.shape[:2] or img2.shape[:2] != img1.shape[:2]:
            raise ValueError('HSI mask and both image grids must have the same shape')
        if patch_size % 2 != 1 or hyperparams['test_stride'] != 1:
            raise ValueError('Masked inference requires odd patches and stride=1')
    model.to(device).eval()
    all_text_features = all_text_features.to(device)

    # 2. ==================== 准备原型和任务归属图 ====================
    try:
        prototype_tensor = torch.stack([prototype_bank[c] for c in all_class_labels]).to(device)
    except KeyError as e:
        raise KeyError(f"推理失败：原型库 prototype_bank 中缺失类别 {e} 的原型。")

    proto_to_task_map = torch.zeros(len(all_class_labels), dtype=torch.long, device=device)
    for i, cls in enumerate(all_class_labels):
        task_found = False
        for t_id, classes_in_task in hyperparams['task_definitions'].items():
            if cls in classes_in_task:
                proto_to_task_map[i] = t_id - 1
                task_found = True
                break
        if not task_found:
            raise ValueError(f"类别 {cls} 在 task_definitions 中未定义！")

    # --- 对输入图像进行镜像填充 ---
    img1_padded = mirror_padding(img1, patch_size)

    # 处理LiDAR可能的不同维度
    if img2.ndim == 2:
        img2_temp = np.expand_dims(img2, axis=-1)
        img2_padded = mirror_padding(img2_temp, patch_size)
    else:
        img2_padded = mirror_padding(img2, patch_size)

    # 3. ==================== 初始化结果图 ====================
    if valid_mask is not None:
        prediction_map = np.zeros(img1.shape[:2], dtype=np.int64)
    else:
        prediction_logits_map = np.zeros(img1.shape[:2] + (len(all_class_labels),), dtype=np.float32)
        count_map = np.zeros(img1.shape[:2], dtype=np.int32)

    # 4. ==================== 滑动窗口推理 ====================
    kwargs = {
        "step": hyperparams["test_stride"],
        "window_size": (patch_size, patch_size),
    }

    # --- 在【填充后的图像】上进行滑动窗口 ---
    if valid_mask is not None:
        from dizhi_data import valid_windows
        windows = valid_windows(img1_padded, img2_padded, valid_mask, patch_size)
        total_windows = int(valid_mask.sum())
    else:
        windows = sliding_window(img1_padded, img2_padded, **kwargs)
        total_windows = count_sliding_window(img1_padded, img2_padded, **kwargs)
    iterations = (total_windows + batch_size - 1) // batch_size

    for batch in tqdm(
            grouper(batch_size, windows),
            total=iterations,
            desc="Inference on the padded image",
    ):
        # --- 数据准备 ---
        valid_batch = [b for b in batch if b is not None]
        if not valid_batch: continue
        data = [b[0] for b in valid_batch]
        data2 = [b[1] for b in valid_batch]
        indices = [b[2:] for b in valid_batch]

        hsi_batch = torch.from_numpy(np.copy(data).transpose(0, 3, 1, 2)).float().to(device)
        lidar_batch = torch.from_numpy(np.copy(data2).transpose(0, 3, 1, 2)).float().to(device)

        # --- 模型推理 ---
        fused_features, all_embeddings = model(hsi_batch, lidar_batch)
        expert_forest = hyperparams.get("expert_forest", None)
        if expert_forest is not None:
            expert_prototype_bank = hyperparams.get("expert_prototype_bank", {})
            use_classifier = hyperparams.get("use_expert_classifier", False) and hasattr(model, "classifier_matrix")
            classifier_residual_weight = float(hyperparams.get("expert_classifier_inference_weight", 0.0))
            adapter_count = len(all_embeddings)
            route_weights = expert_forest.route_weights_over_adapters(
                fused_features,
                all_class_labels,
                adapter_count,
            ).unsqueeze(1)
            final_logits_per_class = []
            for class_pos, class_id in enumerate(all_class_labels):
                path_adapter_indices, path_weights = expert_forest.path_adapter_weights_for_class(
                    fused_features,
                    class_id,
                )
                path_embeddings = torch.stack(
                    [all_embeddings[adapter_idx] for adapter_idx in path_adapter_indices],
                    dim=1,
                )
                fused_path_embedding = torch.sum(path_embeddings * path_weights.unsqueeze(-1), dim=1)
                class_embedding = F.normalize(fused_path_embedding, p=2, dim=-1)
                if class_id in expert_prototype_bank:
                    class_logit = _max_similarity_to_prototypes(
                        class_embedding,
                        expert_prototype_bank[class_id],
                        model.logit_scale.exp(),
                    )
                    if (
                            classifier_residual_weight > 0
                            and use_classifier
                            and str(int(class_id)) in model.classifier_weights
                    ):
                        classifier_target = F.normalize(
                            model.classifier_weights[str(int(class_id))].to(device),
                            p=2,
                            dim=-1,
                        )
                        classifier_logit = model.logit_scale.exp() * torch.sum(
                            class_embedding * classifier_target.unsqueeze(0),
                            dim=1,
                        )
                        classifier_logit = classifier_logit + getattr(
                            model,
                            "classifier_logit_biases",
                            {},
                        ).get(int(class_id), 0.0)
                        class_logit = (
                            (1.0 - classifier_residual_weight) * class_logit
                            + classifier_residual_weight * classifier_logit
                        )
                else:
                    if (
                            hyperparams.get("use_expert_classifier", False)
                            and hasattr(model, "classifier_weights")
                            and str(int(class_id)) in model.classifier_weights
                    ):
                        class_target = F.normalize(
                            model.classifier_weights[str(int(class_id))].to(device),
                            p=2,
                            dim=-1,
                        )
                    else:
                        class_target = F.normalize(all_text_features[class_pos], p=2, dim=-1)
                    class_logit = model.logit_scale.exp() * torch.sum(
                        class_embedding * class_target.unsqueeze(0),
                        dim=1,
                    )
                final_logits_per_class.append(class_logit.unsqueeze(1))
            final_logits = torch.cat(final_logits_per_class, dim=1)
        else:
            sim_f_P = torch.matmul(F.normalize(fused_features, p=2, dim=-1), prototype_tensor.t())
            task_scores = []
            for t_idx in range(num_active_tasks):
                task_mask = (proto_to_task_map == t_idx)
                if task_mask.any():
                    score, _ = torch.max(sim_f_P[:, task_mask], dim=1)
                else:
                    score = torch.full((fused_features.shape[0],), -1e9, device=device)
                task_scores.append(score.unsqueeze(1))
            task_scores_tensor = torch.cat(task_scores, dim=1)
            route_weights = F.softmax(task_scores_tensor, dim=1).unsqueeze(1)
            stacked_embeddings = torch.stack(all_embeddings[:num_active_tasks], dim=1)

            final_embedding = torch.bmm(route_weights, stacked_embeddings).squeeze(1)

            final_embedding_norm = F.normalize(final_embedding, p=2, dim=-1)
            final_logits = model.logit_scale.exp() * final_embedding_norm @ all_text_features.T
        final_logits_cpu = final_logits.cpu().numpy()
        if valid_mask is not None:
            labels = np.asarray(all_class_labels)[final_logits_cpu.argmax(axis=1)]
            for label, (r, c, _, _) in zip(labels, indices):
                prediction_map[r, c] = label
            continue


        # --- 使用“中心像素”策略聚合结果 ---
        pad_width_half = patch_size // 2
        for i, (x_padded, y_padded, w, h) in enumerate(indices):
            # 计算中心像素在【原始图像】坐标系中的位置
            center_x_orig = x_padded - pad_width_half + w // 2
            center_y_orig = y_padded - pad_width_half + h // 2

            # 仅写入原始图像范围内的中心像素。
            if 0 <= center_x_orig < img1.shape[0] and 0 <= center_y_orig < img1.shape[1]:
                prediction_logits_map[center_x_orig, center_y_orig] += final_logits_cpu[i]
                count_map[center_x_orig, center_y_orig] += 1

    # 5. ==================== 后处理 ====================
    print("推理完成，正在进行后处理...")
    # 将没有被任何patch中心覆盖到的像素设为0 (忽略)
    if valid_mask is not None:
        prediction_map[~valid_mask] = 0
        return prediction_map
    unpredicted_mask = (count_map == 0)
    count_map_for_division = np.copy(count_map)
    count_map_for_division[unpredicted_mask] = 1

    final_avg_logits = prediction_logits_map / np.expand_dims(count_map_for_division, axis=-1)

    predicted_relative_indices_map = np.argmax(final_avg_logits, axis=-1)

    labels_lut = np.array(all_class_labels)
    prediction_map = labels_lut[predicted_relative_indices_map]

    prediction_map[unpredicted_mask] = 0

    print("全图预测类别图已生成。")
    return prediction_map

def mask_prediction_to_seen_gt(
        prediction_map: np.ndarray,
        reference_gt: np.ndarray,
        seen_classes,
        is_final_task: bool = False
):
    """Keep task-map predictions only inside currently visible GT regions.

    Intermediate task maps are saved for visual diagnosis, so pixels whose GT
    class has not appeared yet are set to background. The final task keeps the
    complete full-image prediction.
    """
    if is_final_task:
        return prediction_map

    seen_classes = [int(c) for c in seen_classes]
    visible_mask = np.isin(reference_gt, seen_classes)
    masked_prediction = np.zeros_like(prediction_map)
    masked_prediction[visible_mask] = prediction_map[visible_mask]
    return masked_prediction

def save_experiment_results(
        prediction_map: np.ndarray,
        color_prediction_map: np.ndarray,
        incremental_results: dict,
        dataset_name: str,
        model_name: str,
        base_save_dir: str = "./results",
        task_id: int = None,
        valid_mask=None,
):
    """
    保存当前任务或最终模型的预测图、混淆矩阵和评估指标。
    """
    print("正在保存实验结果...")

    # 创建数据集和模型输出目录。
    global _EXPERIMENT_DIR_CACHE
    try:
        _EXPERIMENT_DIR_CACHE
    except NameError:
        _EXPERIMENT_DIR_CACHE = {}
    cache_key = (base_save_dir, dataset_name, model_name)
    if cache_key not in _EXPERIMENT_DIR_CACHE:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        experiment_folder_name = f"{model_name}_{timestamp}"
        _EXPERIMENT_DIR_CACHE[cache_key] = os.path.join(base_save_dir, dataset_name, experiment_folder_name)
    experiment_dir = _EXPERIMENT_DIR_CACHE[cache_key]
    os.makedirs(experiment_dir, exist_ok=True)
    print(f"结果将保存到唯一的实验文件夹: {experiment_dir}")

    # 2. --- 保存最终预测图 ---
    file_prefix = f"task_{task_id}_" if task_id is not None else "final_"
    prediction_mat_path = os.path.join(experiment_dir, f"{file_prefix}prediction_map.mat")
    sio.savemat(prediction_mat_path, {'prediction_map': prediction_map})
    print(f"  - 最终预测类别图 (.mat) 已保存到: {prediction_mat_path}")

    color_map_path = os.path.join(experiment_dir, f"{file_prefix}prediction_color_map.png")
    prediction_png = color_prediction_map[..., ::-1]
    if valid_mask is not None:
        if np.shape(valid_mask) != prediction_map.shape:
            raise ValueError('PNG validity mask and prediction shape mismatch')
        alpha = np.where(valid_mask, 255, 0).astype(np.uint8)
        prediction_png = np.dstack([prediction_png, alpha])  # BGRA for OpenCV
    cv2.imwrite(color_map_path, prediction_png)
    print(f"  - 最终预测颜色图 (可视化) 已保存到: {color_map_path}")

    # 3. --- 遍历所有任务结果，分离并保存每个混淆矩阵 ---

    # 创建仅包含核心指标的字典，排除混淆矩阵
    core_metrics_to_save = {}

    # 遍历 incremental_results 字典 (e.g., "Task_1", "Task_2", "Model_Complexity")
    def convert_json_serializable(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, dict):
            return {str(k): convert_json_serializable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [convert_json_serializable(i) for i in o]
        return o

    for key, value in incremental_results.items():
        if isinstance(value, dict):
            value_to_save = dict(value)
            # 从每个任务的结果字典中，弹出混淆矩阵
            # 假设键名为 'Confusion_matrix'
            confusion_matrix = value_to_save.pop('Confusion matrix', None)

            if confusion_matrix is not None and isinstance(confusion_matrix, np.ndarray):
                # 为该任务的混淆矩阵创建一个单独的 .csv 文件
                cm_filename = f"confusion_matrix_{key}.csv"
                cm_path = os.path.join(experiment_dir, cm_filename)

                # 使用 numpy.savetxt 保存
                np.savetxt(cm_path, confusion_matrix, delimiter=',', fmt='%d')
                print(f"  - {key} 的混淆矩阵 (.csv) 已单独保存到: {cm_path}")

            # 将处理过的 (不含混淆矩阵的) 字典存入新字典
            core_metrics_to_save[key] = value_to_save
        else:
            # 对于非字典类型的值 (如果有的话)，直接复制
            core_metrics_to_save[key] = value

    # 4. --- 保存【只包含核心指标】的JSON文件 ---
    metrics_file_path = os.path.join(experiment_dir, f"{file_prefix}metrics.json")

    # 序列化不含混淆矩阵的指标字典
    core_metrics_to_save = convert_json_serializable(core_metrics_to_save)
    try:
        with open(metrics_file_path, 'w') as f:
            json.dump(core_metrics_to_save, f, indent=4)
        print(f"  - 核心评估指标 (不含混淆矩阵) 已保存到: {metrics_file_path}")
    except TypeError:
        # (类型转换的辅助函数，作为备用方案依然保留)
        def convert(o):
            if isinstance(o, (np.integer, np.int_)): return int(o)
            if isinstance(o, np.floating): return float(o)
            if isinstance(o, np.ndarray): return o.tolist()
            if isinstance(o, dict): return {k: convert(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)): return [convert(i) for i in o]
            return o

        serializable_metrics = convert(core_metrics_to_save)

        with open(metrics_file_path, 'w') as f:
            json.dump(serializable_metrics, f, indent=4)
        print(f"  - 核心评估指标已通过类型转换后成功保存。")

    print("实验结果保存完毕！")

# -*- coding: utf-8 -*-
# Standard library imports
from __future__ import print_function
from __future__ import division

import copy
import gc
import time
from copy import deepcopy

import cv2
# Torch
import torch
import torch.utils.data as data
from einops import rearrange
from thop import profile, clever_format
from torch import optim, nn
from torchsummary import summary

# Numpy, scipy, scikit-image, spectral
import numpy as np
import sklearn.svm
import sklearn.model_selection
from skimage import io

# Visualization
import seaborn as sns
import visdom
import random

import os

from tqdm import tqdm
import torch.nn.functional as F

from diffusion import create_diffusion
from model.dualdiff import Pretrain_Model
from prototype_handler import refresh_classifier_with_prototypes, update_classifier_logit_biases, update_expert_prototype_bank, update_prototype_bank
from utility.convert_to_color_cv2 import convert_to_color_cv2
from utils import (
    metrics,
    convert_to_color_,
    convert_from_color_,
    display_dataset,
    display_lidar_data,
    display_predictions,
    explore_spectrums,
    plot_spectrums,
    sample_gt,
    build_dataset,
    show_results,
    compute_imf_weights,
    get_device,
    padding_image,
    restore_from_padding,
    seed_torch,
)
from datasets import get_dataset, open_file, DATASETS_CONFIG, MultiModalX, PretrainDataset
from model_utils import get_model, comprehensive_validation, train, \
    comprehensive_validation_pro_adapter, train_path_classifier_calibration, train_with_distillation, test_full_image, save_experiment_results, save_input_visualizations, mask_prediction_to_seen_gt
from expert_forest import LLMGuidedExpertForest

import utility.data_split

from datetime import datetime
from pathlib import Path
from experiments.config import PROJECT_ROOT

def run(args):
    """Run the shared benchmark pipeline with dataset-specific configuration."""
    CUDA_DEVICE = get_device(args.cuda)

    # % of training samples
    SAMPLE_PERCENTAGE = args.training_sample
    SAMPLE_TRAIN_VALID = args.train_val_split
    # Data augmentation ?
    FLIP_AUGMENTATION = args.flip_augmentation
    RADIATION_AUGMENTATION = args.radiation_augmentation
    MIXTURE_AUGMENTATION = args.mixture_augmentation
    # Dataset name
    DATASET = args.dataset
    session_output = Path(args.output) / DATASET / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_output = session_output
    run_output.mkdir(parents=True, exist_ok=True)
    # Model name
    MODEL = args.model
    # Number of runs (for cross-validation)
    N_RUNS = args.runs
    # Spatial context size (number of neighbours in each spatial direction)
    PATCH_SIZE = args.patch_size
    # Add some visualization of the spectra ?
    DATAVIZ = args.with_exploration
    # Target folder to store/download/load the datasets
    FOLDER = args.folder
    # Number of epochs to run
    EPOCH = args.epoch
    # Sampling mode, e.g random sampling
    SAMPLING_MODE = args.sampling_mode
    # Pre-computed weights to restore
    CHECKPOINT = args.restore
    # Learning rate for the SGD
    LEARNING_RATE = args.lr
    # Automated class balancing
    CLASS_BALANCING = args.class_balancing
    # Training ground truth file
    TRAIN_GT = args.train_set
    # Testing ground truth file
    TEST_GT = args.test_set
    TEST_STRIDE = args.test_stride
    MEMORY_SIZE_PER_CLASS = args.memory_size_per_class
    LOCAL_CLIP_PATH = args.local_clip_path
    LR_BACKBONE = args.lr_backbone
    LR_PROMPT = args.lr_prompt

    # set random seed
    seed_torch(seed=args.seed)

    # 类增量任务定义
    # Incremental task definitions for this dataset.
    TASK_DEFINITIONS = args.task_definitions

    if args.download is not None and len(args.download) > 0:
        for dataset in args.download:
            get_dataset(dataset, target_folder=FOLDER)
        quit()

    viz = visdom.Visdom(env=DATASET + " " + MODEL)
    if not viz.check_connection:
        print("Visdom is not connected. Did you run 'python -m visdom.server' ?")


    hyperparams = vars(args).copy()
    # Load the dataset
    img1, img2, gt, LABEL_VALUES, IGNORED_LABELS, RGB_BANDS, palette = get_dataset(DATASET, FOLDER)

    # 初始化样本回放内存 (用于存储旧任务的样本坐标)
    replay_memory = []
    # # 记录所有已经见过的类别
    seen_classes = [] # 1-based
    old_model = None # 用于知识蒸馏

    if palette is None:
        # Generate color palette
        palette = {0: (0, 0, 0)}
        for k, color in enumerate(sns.color_palette("hls", len(LABEL_VALUES) - 1)):
            palette[k + 1] = tuple(np.asarray(255 * np.array(color), dtype="uint8"))
    invert_palette = {v: k for k, v in palette.items()}


    def convert_to_color(x):
        return convert_to_color_(x, palette=palette)

    def convert_from_color(x):
        return convert_from_color_(x, palette=invert_palette)


    # Show the image and the ground truth
    display_dataset(img1, gt, RGB_BANDS, LABEL_VALUES, palette, viz)
    display_lidar_data(img2, viz)
    save_input_visualizations(img1, img2, RGB_BANDS, DATASET, base_save_dir=str(run_output))
    color_gt = convert_to_color(gt)

    if DATAVIZ:
        # Data exploration : compute and show the mean spectrums
        mean_spectrums = explore_spectrums(
            img1, gt, LABEL_VALUES, viz, ignored_labels=IGNORED_LABELS
        )
        plot_spectrums(mean_spectrums, viz, title="Mean spectrum/class")

    # Number of classes
    N_CLASSES = len(LABEL_VALUES)
    # Number of bands (last dimension of the image tensor)
    N_BANDS = (img1.shape[-1], img2.shape[-1])

    encoder_folder_path = hyperparams["pretrained_encoder_fold"]
    os.makedirs(encoder_folder_path, exist_ok=True)
    encoder_filename = f"pretrained_encoder_{DATASET}.pth"
    pretrained_encoder_path = os.path.join(encoder_folder_path, encoder_filename)


    # Instantiate the experiment based on predefined networks
    hyperparams.update(
        {
            "n_classes": N_CLASSES,
            "n_bands": N_BANDS,
            "ignored_labels": IGNORED_LABELS,
            "device": CUDA_DEVICE,
            'task_definitions': TASK_DEFINITIONS,
            "pretrained_encoder_path": pretrained_encoder_path,
        }
    )
    hyperparams = dict((k, v) for k, v in hyperparams.items() if v is not None)

    results = []
    # run the experiment several times
    for run in range(N_RUNS):
        seen_classes, replay_memory, old_model = [], [], None
        run_output = session_output / ("run_%d" % (run + 1))
        run_output.mkdir(parents=True, exist_ok=True)
        if TRAIN_GT is not None and TEST_GT is not None:
            full_train_gt = open_file(TRAIN_GT)['TRLabel']
            full_test_gt = open_file(TEST_GT)['TSLabel']
        elif TRAIN_GT is not None:
            full_train_gt = open_file(TRAIN_GT)
            full_test_gt = np.copy(gt)
            w, h = full_test_gt.shape
            full_test_gt[(full_train_gt > 0)[:w, :h]] = 0
        elif TEST_GT is not None:
            full_test_gt = open_file(TEST_GT)
            full_train_gt = np.copy(gt)
            full_train_gt[full_test_gt > 0] = 0
        else:
            # Sample random training spectra
            full_train_gt, full_test_gt = sample_gt(gt, SAMPLE_PERCENTAGE, mode=SAMPLING_MODE)
        print(
            "{} samples selected (over {})".format(
                np.count_nonzero(full_train_gt), np.count_nonzero(gt)
            )
        )
        print(
            "Running an experiment with the {} model".format(MODEL),
            "run {}/{}".format(run + 1, N_RUNS),
        )

        display_predictions(convert_to_color(full_train_gt), viz, caption="Train ground truth")
        display_predictions(convert_to_color(full_test_gt), viz, caption="Test ground truth")

        if CLASS_BALANCING:
            weights = compute_imf_weights(full_train_gt, N_CLASSES, IGNORED_LABELS)
            hyperparams["weights"] = torch.from_numpy(weights)

        # ----------------------------自监督预训练部分---------------------------------------
        if args.do_pretrain and not os.path.exists(pretrained_encoder_path):
            print(f"\n{'=' * 20} 开始自监督预训练 {'=' * 20}")

            # 1a. 创建预训练所需的数据加载器 (无标签，全图所有)
            pretrain_dataset = PretrainDataset(
                hsi_cube=img1,
                lidar_cube=img2,
                gt=full_train_gt,
                patch_size=hyperparams['patch_size']
            )
            pretrain_loader = data.DataLoader(
                dataset=pretrain_dataset,
                batch_size=hyperparams.get("pretrain_batch_size", 128),  # 预训练使用独立的批大小。
                shuffle=True,  # 预训练时必须打乱顺序
                num_workers=hyperparams.get("num_workers", 4),
                pin_memory=True,
                drop_last=True  # 在预训练时，丢弃最后一个不完整的batch
            )

            # 加噪声
            diffusion = create_diffusion(timestep_respacing="1000")

            pretrain_model = Pretrain_Model(
                image_size=hyperparams['patch_size'],
                hsi_channels=N_BANDS[0],
                lidar_channels=N_BANDS[1],
                encoder_dim=hyperparams['vit_dim'],
                encoder_depth=hyperparams['vit_depth'],
                encoder_heads=hyperparams['vit_heads'],
                encoder_mlp_dim=hyperparams['vit_mlp_dim'],
                hsi_hid_chans=hyperparams.get('hsi_hid_chans', 64),
                lidar_hid_chans=hyperparams.get('lidar_hid_chans', 64),
                decoder_dim=hyperparams['decoder_dim'],
                decoder_depth=hyperparams['decoder_depth'],
                decoder_heads=hyperparams['decoder_heads'],
                decoder_mlp_dim=hyperparams['decoder_mlp_dim'],
                masking_ratio=hyperparams['masking_ratio']
            ).to(CUDA_DEVICE)

            # --- 3. 优化器和损失函数 ---
            optimizer_pretrain = optim.AdamW(pretrain_model.parameters(), lr=hyperparams['pretrain_lr'], weight_decay=0.05)
            scheduler_pretrain = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_pretrain, T_0=10, T_mult=2)

            print("开始自监督预训练...")
            for epoch in range(1, hyperparams['pretrain_epochs'] + 1):
                pretrain_model.train()
                total_loss = 0

                for idx, (hsi, lidar)in enumerate(tqdm(pretrain_loader, desc=f"Pretrain Epoch {epoch}")):
                    hsi, lidar = hsi.to(CUDA_DEVICE), lidar.to(CUDA_DEVICE)
                    optimizer_pretrain.zero_grad()

                    # 按采样时间步为两个模态添加噪声。
                    # 随机选择一个噪声时间步 t
                    t = torch.randint(0, diffusion.num_timesteps, (hsi.shape[0],), device=CUDA_DEVICE)
                    # 根据 t，为干净的图像hsi添加噪声，得到 hsi_t
                    noise_hsi = torch.randn_like(hsi)
                    hsi_t = diffusion.q_sample(hsi, t, noise_hsi)
                    # 为 LiDAR 添加噪声。
                    noise_lidar = torch.randn_like(lidar)
                    lidar_t = diffusion.q_sample(lidar, t, noise_lidar)
                    # --------------------------------------------------------------------------------

                    # --------------------------- 预训练模型前向传播 -------------------------------------
                    loss_hsi, loss_lidar, loss_hsi_cross, loss_lidar_cross = pretrain_model(
                        hsi_noisy=hsi_t,
                        lidar_noisy=lidar_t,
                        t=t
                    )
                    lambda_cross = hyperparams.get("lambda_cross", 0.1)

                    # 将同模态和跨模态损失组合
                    loss_recon_total = loss_hsi + loss_lidar
                    loss_cross_total = loss_hsi_cross + loss_lidar_cross

                    loss = loss_recon_total + lambda_cross * loss_cross_total

                    # --- 反向传播与优化 ---
                    loss.backward()
                    optimizer_pretrain.step()
                    total_loss += loss.item()

                # --- Epoch 结束 ---
                scheduler_pretrain.step()
                avg_loss = total_loss / len(pretrain_loader)
                print(f"Pretrain Epoch {epoch}/{hyperparams['pretrain_epochs']}, Average Loss: {avg_loss:.4f}")


            # --- 4. 训练结束，只保存编码器的权重 ---
            encoder_weights = pretrain_model.encoder.state_dict()
            save_path = hyperparams["pretrained_encoder_path"]
            torch.save(encoder_weights, save_path)
            print(f"预训练完成！编码器权重已保存到: {save_path}")
            # # 清理内存
            # del mae_model, encoder_for_pretrain, optimizer_pretrain, pretrain_loader
            # 清理内存，为增量学习做准备
            del pretrain_model, optimizer_pretrain, scheduler_pretrain, pretrain_loader
            torch.cuda.empty_cache()

        # --------------增量任务开始前先用平衡的有标签数据微调 backbone--------------


        # ----------------------------增量学习部分---------------------------------------
        print(f"\n{'=' * 20} 开始增量学习 {'=' * 20}")

        model, _, loss, hyperparams = get_model(MODEL, **hyperparams)

        # 2. 加载预训练的主干网络权重
        pretrained_encoder_path = hyperparams["pretrained_encoder_path"]
        if os.path.exists(pretrained_encoder_path):
            print(f"正在从 {pretrained_encoder_path} 加载预训练权重...")

            # a. 加载预训练的 state_dict
            pretrained_weights = torch.load(pretrained_encoder_path, map_location=CUDA_DEVICE)

            # b. 直接将权重加载到 backbone 子模块中
            #    因为 self.image_encoder_backbone 的结构和预训练的 VisionTransformerEncoder 完全一样
            model.backbone.load_state_dict(pretrained_weights)

            print("预训练权重加载成功！")
        else:
            print("警告：未找到预训练权重文件。")


        # 计算下参数量------------------------------------------
        input_1 = torch.randn(1, N_BANDS[0], PATCH_SIZE, PATCH_SIZE)
        input_2 = torch.randn(1, N_BANDS[1], PATCH_SIZE, PATCH_SIZE)
        input_1 = input_1.to(CUDA_DEVICE)
        input_2 = input_2.to(CUDA_DEVICE)

        def dropout_hook(m, x, y):
            m.total_ops = torch.zeros(1)
            m.total_params = torch.zeros(1)


        custom_ops = {
            nn.Dropout: dropout_hook,
            nn.Dropout2d: dropout_hook,
            nn.Dropout3d: dropout_hook,
        }

        flops, params = profile(model, inputs=(input_1,input_2),custom_ops=custom_ops)
        Flops, Params = clever_format([flops, params], "%.3f")
        # ----------------------------------


        model.to(CUDA_DEVICE)

        
        print("Text branch disabled: class targets are learned classifier weights.")

        frozen_shared_modules = [
            "dimen_redu_hsi",
            "dimen_redu_lidar",
            "backbone",
            "gated_fusion",
            "CrossAttentionFusion",
        ]
        for module_name in frozen_shared_modules:
            if hasattr(model, module_name):
                getattr(model, module_name).requires_grad_(True)
                getattr(model, module_name).train()
        hyperparams["freeze_shared_extractor"] = False
        hyperparams["use_expert_classifier"] = True
        hyperparams["lambda_proto_anchor"] = 0.2
        hyperparams["lambda_adapter_proto_anchor"] = 0.1
        hyperparams["classifier_calibration_epoch"] = 0
        hyperparams["classifier_calibration_anchor_weight"] = 1.0
        hyperparams["expert_classifier_inference_weight"] = 0.0
        hyperparams["expert_prototype_max_k"] = 3
        hyperparams["expert_prototype_min_cluster_size"] = 8
        hyperparams["expert_prototype_kmeans_iter"] = 10
        print("Shared feature extractor is trainable for the base session and will be frozen afterwards.")
        expert_forest = LLMGuidedExpertForest.from_dataset(
            DATASET,
            base_dir=str(PROJECT_ROOT),
            device=CUDA_DEVICE,
            top_k=2,
            route_scale=1.0,
        )
        hyperparams["expert_forest"] = expert_forest
        model.adapters = torch.nn.ModuleList()
        print("Expert forest mode: reset task adapters; adapters will be created by LLM-guided experts.")
        print(expert_forest.summary())

        prototype_bank = {}  # 初始化原型库
        expert_prototype_bank = {}
        hyperparams["expert_prototype_bank"] = expert_prototype_bank
        incremental_results = {}
        # 对每个任务进行训练
        for task_id in range(1,len(TASK_DEFINITIONS) + 1):
            print(f"\n{'=' * 20} 开始任务 {task_id} {'=' * 20}")

            print(f"为任务 {task_id} 注册专家并创建专家级 adapter...")


            # 准备当前任务所需的各种 gt 标签图
            # ---------------准备训练用的 gt----------------
            # 获取当前任务的新增类别
            new_classes = TASK_DEFINITIONS[task_id]
            train_gt_new = np.zeros_like(full_train_gt)
            # 逐个元素找出所有的点
            for cls in new_classes:
                train_gt_new[full_train_gt == cls] = cls

            # Rehearsal-free setting: no raw-sample replay is mixed into the task training data.
            train_gt_for_this_task = train_gt_new

            
            # 测试集包含当前已见的全部类别
            # 合并当前新增类别与历史已见类别
            current_seen_classes = seen_classes + new_classes
            # 将从 1 开始的类别标签映射为从 0 开始的特征索引
            model.ensure_classifiers(current_seen_classes)
            current_text_features_for_task = model.classifier_matrix(current_seen_classes).detach().to(CUDA_DEVICE)
            indices_to_slice = [cls - 1 for cls in current_seen_classes]
            # 从预编码的all_text_features中按对应的索引取出对应的文本特征

            base_adapter_index = None
            if task_id == 1:
                base_adapter_index = model.add_adapter()
                model.ensure_classifiers(current_seen_classes)
                expert_forest.freeze_all_adapters_except(model, base_adapter_index)
                hyperparams["current_adapter_index"] = base_adapter_index
                base_dataset = MultiModalX(img1, img2, train_gt_for_this_task, **hyperparams)
                base_loader = data.DataLoader(
                    base_dataset,
                    batch_size=hyperparams["batch_size"],
                    shuffle=True,
                )
                base_shared_params = []
                for module_name in frozen_shared_modules:
                    if hasattr(model, module_name):
                        base_shared_params.extend(list(getattr(model, module_name).parameters()))
                base_optimizer = torch.optim.AdamW([
                    {'params': base_shared_params, 'lr': hyperparams['lr_prompt'] * 0.1},
                    {'params': model.adapters[base_adapter_index].parameters(), 'lr': hyperparams['lr_prompt']},
                    {'params': [model.classifier_weights[str(cls)] for cls in current_seen_classes], 'lr': hyperparams['lr_prompt']},
                    {'params': model.logit_scale, 'lr': hyperparams['lr_prompt']}
                ])
                base_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    base_optimizer,
                    T_max=hyperparams["epoch"],
                )
                print(f"Training shared base adapter={base_adapter_index} on all base classes={new_classes}")
                train_with_distillation(
                    model=model,
                    old_model=None,
                    optimizer=base_optimizer,
                    criterion=loss,
                    data_loader=base_loader,
                    epoch=hyperparams["epoch"],
                    current_text_features=current_text_features_for_task,
                    current_seen_indices=current_seen_classes,
                    task_id=task_id,
                    hyperparams=hyperparams,
                    prototype_bank=prototype_bank,
                    scheduler=base_scheduler,
                    display=viz
                )
                for module_name in frozen_shared_modules:
                    if hasattr(model, module_name):
                        getattr(model, module_name).requires_grad_(False)
                        getattr(model, module_name).eval()
                hyperparams["freeze_shared_extractor"] = True
                print("Base session finished; shared feature extractor is now frozen for incremental sessions.")

            expert_registrations = expert_forest.register_task(
                new_classes,
                model,
                is_base=(task_id == 1),
                clone_from_adapter=base_adapter_index,
            )
            print(f"Expert forest registrations for task {task_id}: {expert_registrations}")


            test_gt_for_this_task = np.zeros_like(full_test_gt)
            for cls in current_seen_classes:
                test_gt_for_this_task[full_test_gt == cls] = cls

            test_dataset = MultiModalX(img1, img2, test_gt_for_this_task, **hyperparams)
            test_loader = data.DataLoader(
                test_dataset,
                batch_size=hyperparams["batch_size"],
            )


            # ---------------下面对每个任务内部的样本进行训练和验证----------------
            print("训练时使用的模型对象ID（train）:", id(model))


            if task_id == 1:
                print("Base expert roots are cloned from the fully trained base adapter; skip extra per-root specialization.")
            else:
                print("开始按专家森林训练当前任务的 adapters...")
                model.ensure_classifiers(current_seen_classes)
            for expert_id, expert_classes in ([] if task_id == 1 else expert_registrations):
                expert_meta = expert_forest.experts[expert_id]
                adapter_index = int(expert_meta["adapter_index"])
                expert_forest.freeze_all_adapters_except(model, adapter_index)
                hyperparams["current_adapter_index"] = adapter_index

                contrast_classes = expert_forest.contrast_classes_for(
                    expert_classes,
                    new_classes,
                )
                expert_train_gt = np.zeros_like(full_train_gt)
                for cls in contrast_classes:
                    expert_train_gt[full_train_gt == cls] = cls

                model.ensure_classifiers(contrast_classes)
                for classifier_param in model.classifier_weights.values():
                    classifier_param.requires_grad_(False)
                for cls in contrast_classes:
                    model.classifier_weights[str(cls)].requires_grad_(True)
                expert_dataset = MultiModalX(img1, img2, expert_train_gt, **hyperparams)
                expert_loader = data.DataLoader(
                    expert_dataset,
                    batch_size=hyperparams["batch_size"],
                    shuffle=True,
                )
                expert_optimizer = torch.optim.AdamW([
                    {'params': model.adapters[adapter_index].parameters(), 'lr': hyperparams['lr_prompt']},
                    {'params': [model.classifier_weights[str(cls)] for cls in contrast_classes], 'lr': hyperparams['lr_prompt']},
                    {'params': model.logit_scale, 'lr': hyperparams['lr_prompt']}
                ])
                expert_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    expert_optimizer,
                    T_max=hyperparams["epoch"],
                )

                print(
                    f"Training expert={expert_id}, adapter={adapter_index}, "
                    f"owned_classes={expert_classes}, contrast_classes={contrast_classes}"
                )
                train_with_distillation(
                    model=model,
                    old_model=None,
                    optimizer=expert_optimizer,
                    criterion=loss,
                    data_loader=expert_loader,
                    epoch=hyperparams["epoch"],
                    current_text_features=current_text_features_for_task,
                    current_seen_indices=current_seen_classes,
                    task_id=task_id,
                    hyperparams=hyperparams,
                    prototype_bank=prototype_bank,
                    scheduler=expert_scheduler,
                    display=viz
                )

            if task_id > 1:
                calibration_gt = np.zeros_like(full_train_gt)
                for cls in new_classes:
                    calibration_gt[full_train_gt == cls] = cls
                calibration_dataset = MultiModalX(img1, img2, calibration_gt, **hyperparams)
                calibration_loader = data.DataLoader(
                    calibration_dataset,
                    batch_size=hyperparams["batch_size"],
                    shuffle=True,
                )
                train_path_classifier_calibration(
                    model=model,
                    data_loader=calibration_loader,
                    current_seen_indices=current_seen_classes,
                    trainable_classes=new_classes,
                    hyperparams=hyperparams,
                    criterion=loss,
                )


            # a. 更新原型库
            prototype_bank = update_prototype_bank(
                model=model,
                new_classes=new_classes,
                full_train_gt=full_train_gt,
                img1=img1,
                img2=img2,
                hyperparams=hyperparams,
                prototype_bank=prototype_bank
            )
            expert_forest.update_centers(prototype_bank)
            expert_prototype_bank = update_expert_prototype_bank(
                model=model,
                expert_forest=expert_forest,
                new_classes=new_classes,
                full_train_gt=full_train_gt,
                img1=img1,
                img2=img2,
                hyperparams=hyperparams,
                expert_prototype_bank=expert_prototype_bank
            )
            hyperparams["expert_prototype_bank"] = expert_prototype_bank
            refresh_classifier_with_prototypes(
                model=model,
                class_ids=current_seen_classes,
                expert_prototype_bank=expert_prototype_bank,
                hyperparams=hyperparams,
            )
            update_classifier_logit_biases(
                model=model,
                class_ids=current_seen_classes,
                expert_prototype_bank=expert_prototype_bank,
                hyperparams=hyperparams,
            )
            current_text_features_for_task = model.classifier_matrix(current_seen_classes).detach().to(CUDA_DEVICE)
            print(expert_forest.summary())


            print(f"\n--- 任务 {task_id} 全面诊断验证 ---")

            metrics_results = comprehensive_validation_pro_adapter(
                model,
                test_loader,
                current_text_features_for_task,
                current_seen_classes,
                hyperparams,
                prototype_bank=prototype_bank,
                num_active_tasks=task_id
            )
            task_key = f"Task_{task_id}"
            incremental_results[task_key] = metrics_results
            # 每一次验证都打印详细的验证报告
            print(f"任务 {task_id} 验证报告 (已见类别: {current_seen_classes}):")
            print(f"  Overall Accuracy (OA): {metrics_results['Accuracy']:.2f}%")
            print(f"  Average Accuracy (AA): {metrics_results['AA']:.2f}%")
            print(f"  Kappa Coefficient: {metrics_results['Kappa']:.4f}")

            print("  每个全局类别的准确率 (Recall):")
            per_class_recall = metrics_results["Per_class_recall"]
            all_possible_labels_in_gt = np.unique(
                [l for l in np.unique(full_train_gt) if l not in hyperparams["ignored_labels"]])

            for global_label in all_possible_labels_in_gt:
                label_idx = global_label - 1  # 转换为0-based索引

                if global_label in current_seen_classes:
                    print(f"    - Class {global_label}: {per_class_recall[int(label_idx)] * 100:.2f}%")
            # --------------------------------- 验证结束 ------------------------------------------


            # --------------更新已见类别与任务状态----------
            #  把new_classes并入到存量类别seen_classes中，更新已见过的类别列表，为下一次循环做准备
            print(f"Saving full-image inference for task {task_id}...")
            task_prototypes = {k: v for k, v in prototype_bank.items() if k in current_seen_classes}
            task_classifier_features = model.classifier_matrix(current_seen_classes).detach().to(CUDA_DEVICE)
            task_prediction = test_full_image(
                model=model,
                img1=img1,
                img2=img2,
                hyperparams=hyperparams,
                all_text_features=task_classifier_features,
                all_class_labels=current_seen_classes,
                prototype_bank=task_prototypes,
                num_active_tasks=task_id
            )
            is_final_task = task_id == len(TASK_DEFINITIONS)
            task_prediction = mask_prediction_to_seen_gt(
                task_prediction,
                gt,
                current_seen_classes,
                is_final_task=is_final_task
            )
            task_color_prediction = convert_to_color_cv2(task_prediction, DATASET)
            save_experiment_results(
                prediction_map=task_prediction,
                color_prediction_map=task_color_prediction,
                incremental_results=incremental_results,
                dataset_name=DATASET,
                model_name=MODEL,
                base_save_dir=str(run_output),
                task_id=task_id
            )

            seen_classes.extend(new_classes)
            print(f"任务 {task_id} 结束。目前所有已学类别: {seen_classes}")


            replay_memory = []
            print("Rehearsal-free mode: raw-sample replay memory remains disabled.")

            # d. 【重要】更新导师模型
            print("更新导师模型以备下一个任务使用...")
            old_model = deepcopy(model)
            # 将导师模型移到CPU以节省GPU显存，在训练函数开始时再移回GPU
            old_model.to('cpu')

            # --- 循环结束，所有task都训练完成了 ---
        print("\n所有增量学习任务完成！")


        print("\n所有增量学习任务完成！开始最终全图推理与评估...")

        # a. 准备所有类别的【全局整数标签】列表 (1-based)
        #    从 TASK_DEFINITIONS 收集全部已学习类别
        
        all_class_labels = []
        for task_id in sorted(TASK_DEFINITIONS.keys()):
            all_class_labels.extend(TASK_DEFINITIONS[task_id])
        # 去重并排序，确保顺序正确
        all_class_labels = sorted(list(set(all_class_labels)))

        # 再次确认剔除忽略标签 (如果 all_class_labels 中可能包含)
        all_class_labels = [l for l in all_class_labels if l not in IGNORED_LABELS]

        print(f"将对以下所有类别ID进行推理: {all_class_labels}")

        # b. 从最终的 prototype_bank 中确认所有原型都已生成
        final_prototypes = {k: v for k, v in prototype_bank.items() if k in all_class_labels}
        if len(final_prototypes) != len(all_class_labels):
            # 打印出具体差异，方便调试
            missing_protos = set(all_class_labels) - set(final_prototypes.keys())
            extra_protos = set(final_prototypes.keys()) - set(all_class_labels)
            print(f"警告：最终原型库中的类别与所有可能类别不匹配！")
            if missing_protos:
                print(f"  原型库中缺失以下类别的原型: {missing_protos}")
            if extra_protos:
                print(f"  原型库中有多余的原型: {extra_protos}")


        # c. 准备与 all_class_labels 顺序一致的文本特征
        #    假设 all_text_features 的第i行对应类别 i+1
        model.ensure_classifiers(all_class_labels)
        final_text_features = model.classifier_matrix(all_class_labels).detach().to(CUDA_DEVICE)

        # d. 获取总任务数
        num_total_tasks = len(TASK_DEFINITIONS)

        print("测试时使用的模型对象ID（test）:", id(model))
        start_time = time.time()
        # --- 2. 调用 test_full_image 函数 ---
        prediction = test_full_image(
            model=model,
            img1=img1,
            img2=img2,
            hyperparams=hyperparams,
            all_text_features=final_text_features,
            all_class_labels=all_class_labels,
            prototype_bank=final_prototypes,
            num_active_tasks=num_total_tasks
        )
        end_time = time.time()
        inference_time = end_time - start_time
        print("正在生成并显示颜色预测图...")

        # a. 将预测的类别图转换为颜色图
        color_prediction = convert_to_color_cv2(prediction, DATASET)

        incremental_results['Model_Complexity'] = {
            'FLOPs': Flops,
            'Params': Params,
            'inference_time':inference_time
        }

        save_experiment_results(
            prediction_map=prediction,
            color_prediction_map=color_prediction,
            incremental_results=incremental_results,  # 只传入这一个结果字典
            dataset_name=DATASET,
            model_name=MODEL,
            base_save_dir=str(run_output)
        )


        # b. 在Visdom中显示
        display_predictions(
            color_prediction,
            viz,
            gt=convert_to_color(full_test_gt),
            caption="Prediction vs. test ground truth",
        )

        # c. 准备用于OpenCV显示的GT颜色图
        gt_c = convert_to_color_cv2(gt, DATASET)
        save_filename = str(run_output / f"GT_{DATASET}.png")
        cv2.imwrite(save_filename, gt_c[..., ::-1])

        # # d. 使用OpenCV显示图像 (OpenCV是BGR格式, 需要通道转换)

# -*- coding: utf-8 -*-
# Python 2/3 compatiblity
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
from torch import optim, nn

# Numpy, scipy, scikit-image, spectral
import numpy as np
import sklearn.svm
import sklearn.model_selection
from skimage import io

# Visualization
import seaborn as sns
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
import argparse


from pathlib import Path
from dizhi_data import NAMES, COLORS, split_labels, save_geotiff

# Disable interactive displays; save visualizations to disk.
def _no_display(*args, **kwargs):
    pass
display_dataset = display_lidar_data = display_predictions = save_input_visualizations = _no_display


def run(args, bundle):
    CUDA_DEVICE = get_device(args.cuda)
    
    SAMPLE_PERCENTAGE = args.training_sample
    SAMPLE_TRAIN_VALID = args.train_val_split
    FLIP_AUGMENTATION = args.flip_augmentation
    RADIATION_AUGMENTATION = args.radiation_augmentation
    MIXTURE_AUGMENTATION = args.mixture_augmentation
    DATASET = args.dataset
    MODEL = args.model
    N_RUNS = args.runs
    PATCH_SIZE = args.patch_size
    DATAVIZ = args.with_exploration
    FOLDER = args.folder
    EPOCH = args.epoch
    SAMPLING_MODE = args.sampling_mode
    CHECKPOINT = args.restore
    LEARNING_RATE = args.lr
    CLASS_BALANCING = args.class_balancing
    TRAIN_GT = args.train_set
    TEST_GT = args.test_set
    TEST_STRIDE = args.test_stride
    MEMORY_SIZE_PER_CLASS = args.memory_size_per_class
    LOCAL_CLIP_PATH = args.local_clip_path
    LR_BACKBONE = args.lr_backbone
    LR_PROMPT = args.lr_prompt
    
    seed_torch(seed=args.seed)
    
    TASK_DEFINITIONS = args.task_definitions
    viz = None
    
    hyperparams = vars(args).copy()
    hyperparams.pop('gt', None)  # Path option; GT arrays are passed positionally.
    img1, img2, gt, valid_mask, geo_meta, report = bundle
    LABEL_VALUES = NAMES[:args.nclasses+1]
    IGNORED_LABELS = [0]
    RGB_BANDS = (7,4,2) if img1.shape[-1] >= 8 else (0,0,0)
    palette = {i: tuple(c) for i,c in enumerate(COLORS[:args.nclasses+1])}
    hyperparams['hsi_valid_mask'] = valid_mask
    hyperparams['metric_n_classes'] = args.nclasses
    
    replay_memory = []
    seen_classes = [] # 1-based
    old_model = None # 用于知识蒸馏
    
    if palette is None:
        palette = {0: (0, 0, 0)}
        for k, color in enumerate(sns.color_palette("hls", len(LABEL_VALUES) - 1)):
            palette[k + 1] = tuple(np.asarray(255 * np.array(color), dtype="uint8"))
    invert_palette = {v: k for k, v in palette.items()}
    
    def convert_to_color(x):
        return convert_to_color_(x, palette=palette)
    
    def convert_from_color(x):
        return convert_from_color_(x, palette=invert_palette)
    
    display_dataset(img1, gt, RGB_BANDS, LABEL_VALUES, palette, viz)
    display_lidar_data(img2, viz)
    save_input_visualizations(img1, img2, RGB_BANDS, DATASET, base_save_dir=args.output)
    color_gt = convert_to_color(gt)
    
    if DATAVIZ:
        mean_spectrums = explore_spectrums(
            img1, gt, LABEL_VALUES, viz, ignored_labels=IGNORED_LABELS
        )
        plot_spectrums(mean_spectrums, viz, title="Mean spectrum/class")
    
    N_CLASSES = len(LABEL_VALUES)
    N_BANDS = (img1.shape[-1], img2.shape[-1])
    
    encoder_folder_path = hyperparams["pretrained_encoder_fold"]
    encoder_filename = f"pretrained_encoder_{DATASET}_h{N_BANDS[0]}_s{N_BANDS[1]}_p{PATCH_SIZE}_d{args.vit_dim}_l{args.vit_depth}_m{args.vit_mlp_dim}.pth"
    os.makedirs(encoder_folder_path, exist_ok=True)
    pretrained_encoder_path = os.path.join(encoder_folder_path, encoder_filename)
    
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
    for run in range(N_RUNS):
        seen_classes, replay_memory, old_model = [], [], None
        run_output = Path(args.output) / ('run_%d' % (run+1))
        run_output.mkdir(parents=True, exist_ok=True)
        full_train_gt, full_test_gt, split_counts = split_labels(
            gt, args.nclasses, int(SAMPLE_PERCENTAGE), args.test_per_class, args.seed+run, PATCH_SIZE)
        np.savez_compressed(run_output / 'split.npz', train_gt=full_train_gt, test_gt=full_test_gt)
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
    
        if args.do_pretrain and not os.path.exists(hyperparams['pretrained_encoder_path']):
            print(f"\n{'=' * 20} 开始自监督预训练 {'=' * 20}")
    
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
                drop_last=False
            )
    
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
    
            optimizer_pretrain = optim.AdamW(pretrain_model.parameters(), lr=hyperparams['pretrain_lr'], weight_decay=0.05)
            scheduler_pretrain = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_pretrain, T_0=10, T_mult=2)
    
            print("开始自监督预训练...")
            for epoch in range(1, hyperparams['pretrain_epochs'] + 1):
                pretrain_model.train()
                total_loss = 0
    
                for idx, (hsi, lidar)in enumerate(tqdm(pretrain_loader, desc=f"Pretrain Epoch {epoch}")):
                    hsi, lidar = hsi.to(CUDA_DEVICE), lidar.to(CUDA_DEVICE)
                    optimizer_pretrain.zero_grad()
    
                    t = torch.randint(0, diffusion.num_timesteps, (hsi.shape[0],), device=CUDA_DEVICE)
                    noise_hsi = torch.randn_like(hsi)
                    hsi_t = diffusion.q_sample(hsi, t, noise_hsi)
                    noise_lidar = torch.randn_like(lidar)
                    lidar_t = diffusion.q_sample(lidar, t, noise_lidar)
    
                    loss_hsi, loss_lidar, loss_hsi_cross, loss_lidar_cross = pretrain_model(
                        hsi_noisy=hsi_t,
                        lidar_noisy=lidar_t,
                        t=t
                    )
    
                    lambda_cross = hyperparams.get("lambda_cross", 0.1)
    
                    loss_recon_total = loss_hsi + loss_lidar
                    loss_cross_total = loss_hsi_cross + loss_lidar_cross
    
                    loss = loss_recon_total + lambda_cross * loss_cross_total
    
                    loss.backward()
                    optimizer_pretrain.step()
                    total_loss += loss.item()
    
                scheduler_pretrain.step()
                avg_loss = total_loss / len(pretrain_loader)
                print(f"Pretrain Epoch {epoch}/{hyperparams['pretrain_epochs']}, Average Loss: {avg_loss:.4f}")
    
            encoder_weights = {'backbone': pretrain_model.encoder.state_dict(),
                               'dimen_redu_hsi': pretrain_model.dimen_redu_hsi.state_dict(),
                               'dimen_redu_lidar': pretrain_model.dimen_redu_lidar.state_dict()}
            save_path = hyperparams["pretrained_encoder_path"]
            torch.save(encoder_weights, save_path)
            print(f"预训练完成！编码器权重已保存到: {save_path}")
            del pretrain_model, optimizer_pretrain, scheduler_pretrain, encoder_weights, pretrain_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
        print(f"\n{'=' * 20} 开始增量学习 {'=' * 20}")
    
        model, _, loss, hyperparams = get_model(MODEL, **hyperparams)
    
        pretrained_encoder_path = hyperparams["pretrained_encoder_path"]
        if os.path.exists(pretrained_encoder_path):
            print(f"正在从 {pretrained_encoder_path} 加载预训练权重...")
    
            pretrained_weights = torch.load(pretrained_encoder_path, map_location=CUDA_DEVICE)
    
            if 'backbone' in pretrained_weights:
                for module_name in ('backbone', 'dimen_redu_hsi', 'dimen_redu_lidar'):
                    getattr(model, module_name).load_state_dict(pretrained_weights[module_name])
            else:
                model.backbone.load_state_dict(pretrained_weights)
    
            print("预训练权重加载成功！")
        else:
            print("警告：未找到预训练权重文件。")
    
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
            base_dir=os.path.dirname(os.path.abspath(__file__)),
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
        for task_id in range(1,len(TASK_DEFINITIONS) + 1):
            print(f"\n{'=' * 20} 开始任务 {task_id} {'=' * 20}")
    
            print(f"为任务 {task_id} 注册专家并创建专家级 adapter...")
    
            new_classes = TASK_DEFINITIONS[task_id]
            train_gt_new = np.zeros_like(full_train_gt)
            for cls in new_classes:
                train_gt_new[full_train_gt == cls] = cls
    
            train_gt_for_this_task = train_gt_new
    
            current_seen_classes = seen_classes + new_classes
            model.ensure_classifiers(current_seen_classes)
            current_text_features_for_task = model.classifier_matrix(current_seen_classes).detach().to(CUDA_DEVICE)
            indices_to_slice = [cls - 1 for cls in current_seen_classes]
    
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
    
            print(f"Saving full-image inference for task {task_id}...")
            task_prototypes = {k: v for k, v in prototype_bank.items() if k in current_seen_classes}
            task_classifier_features = model.classifier_matrix(current_seen_classes).detach().to(CUDA_DEVICE)
            from dizhi_data import stage_visibility
            task_mask = stage_visibility(valid_mask, gt, current_seen_classes, task_id == len(TASK_DEFINITIONS))
            task_hyperparams = dict(hyperparams, hsi_valid_mask=task_mask)
            task_inference_start = time.time()
            task_prediction = test_full_image(
                model=model,
                img1=img1,
                img2=img2,
                hyperparams=task_hyperparams,
                all_text_features=task_classifier_features,
                all_class_labels=current_seen_classes,
                prototype_bank=task_prototypes,
                num_active_tasks=task_id
            )
            task_inference_time = time.time() - task_inference_start
            is_final_task = task_id == len(TASK_DEFINITIONS)
            from final_complexity import measure
            task_complexity = measure(model, hyperparams['n_bands'], PATCH_SIZE, task_inference_time)
            incremental_results['Model_Complexity'] = task_complexity
            task_color_prediction = convert_to_color_cv2(task_prediction, DATASET)
            save_experiment_results(
                prediction_map=task_prediction,
                color_prediction_map=task_color_prediction,
                incremental_results=incremental_results,
                dataset_name=DATASET,
                model_name=MODEL,
                base_save_dir=str(run_output),
                task_id=task_id,
                valid_mask=task_mask,
            )
    
            import shutil
            for suffix in ('', '_preview'):
                shutil.copy2(Path(args.output)/'input_visualizations'/f'GT_task{task_id}{suffix}.png',
                             run_output/f'GT_{DATASET}_task{task_id}{suffix}.png')
            seen_classes.extend(new_classes)
            print(f"任务 {task_id} 结束。目前所有已学类别: {seen_classes}")
    
            replay_memory = []
            print("Rehearsal-free mode: raw-sample replay memory remains disabled.")
    
            old_model = None  # Existing expert-forest trainer passes old_model=None; no unused deep copy.
    
        print("\n所有增量学习任务完成！")
    
        print("\n所有增量学习任务完成！开始最终全图推理与评估...")
    
        all_class_labels = []
        for task_id in sorted(TASK_DEFINITIONS.keys()):
            all_class_labels.extend(TASK_DEFINITIONS[task_id])
        all_class_labels = sorted(list(set(all_class_labels)))
    
        all_class_labels = [l for l in all_class_labels if l not in IGNORED_LABELS]
    
        print(f"将对以下所有类别ID进行推理: {all_class_labels}")
    
        final_prototypes = {k: v for k, v in prototype_bank.items() if k in all_class_labels}
        if len(final_prototypes) != len(all_class_labels):
            missing_protos = set(all_class_labels) - set(final_prototypes.keys())
            extra_protos = set(final_prototypes.keys()) - set(all_class_labels)
            print(f"警告：最终原型库中的类别与所有可能类别不匹配！")
            if missing_protos:
                print(f"  原型库中缺失以下类别的原型: {missing_protos}")
            if extra_protos:
                print(f"  原型库中有多余的原型: {extra_protos}")
    
        model.ensure_classifiers(all_class_labels)
        final_text_features = model.classifier_matrix(all_class_labels).detach().to(CUDA_DEVICE)
    
        num_total_tasks = len(TASK_DEFINITIONS)
    
        print("测试时使用的模型对象ID（test）:", id(model))
        torch.save({'model_state_dict': model.state_dict(),
                    'prototype_bank': prototype_bank, 'expert_prototype_bank': expert_prototype_bank,
                    'expert_forest': expert_forest, 'classes': all_class_labels,
                    'task_definitions': TASK_DEFINITIONS, 'report': report,
                    'architecture': {k: hyperparams.get(k) for k in ('n_bands','patch_size','vit_dim','vit_depth','vit_heads','vit_mlp_dim','embedding_dim')}},
                   run_output / 'final_checkpoint.pth')
        # Last task already inferred the complete valid footprint; reuse it.
        prediction = task_prediction
        prediction[~valid_mask] = 0
        save_geotiff(run_output / 'final_prediction.tif', prediction, geo_meta)
        inference_time = task_inference_time

        print("正在生成并显示颜色预测图...")
    
        color_prediction = convert_to_color_cv2(prediction, DATASET)
    
        incremental_results['Model_Complexity'] = task_complexity
        import json
        (run_output / 'model_complexity.json').write_text(
            json.dumps({'Model_Complexity':task_complexity},indent=2),encoding='utf-8')
    
        save_experiment_results(
            prediction_map=prediction,
            color_prediction_map=color_prediction,
            incremental_results=incremental_results,  # 只传入这一个结果字典
            dataset_name=DATASET,
            model_name=MODEL,
            base_save_dir=str(run_output),
            valid_mask=valid_mask,
        )
    
        display_predictions(
            color_prediction,
            viz,
            gt=convert_to_color(full_test_gt),
            caption="Prediction vs. test ground truth",
        )
    
        # Reuse the GT exported with the same raw-HSI mask/crop as both modalities.
        import shutil
        shutil.copy2(Path(args.output) / 'input_visualizations' / 'GT.png',
                     run_output / f"GT_{DATASET}.png")
    

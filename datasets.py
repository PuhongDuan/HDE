# -*- coding: utf-8 -*-
"""
This file contains the PyTorch dataset for multi-modal data and
related helpers.
"""
import random

import spectral
import numpy as np
import torch
import torch.utils
import torch.utils.data
import os

from sklearn.decomposition import PCA
from tqdm import tqdm
import torch.nn.functional as F
import torch.utils.data as data

try:
    # Python 3
    from urllib.request import urlretrieve
except ImportError:
    # Python 2
    from urllib import urlretrieve

from utils import open_file, padding_image

DATASETS_CONFIG = {
    "Houston2013": {
        "urls": [],
    },
    "Houston2018": {
        "urls": [],
    },
    "Trento":{
        "urls": [],
    },
    "Augsburg":{
        "urls": [],
    },
    "MUUFL": {
        "urls": [],
    },
    "Berlin": {
        "urls": [],
    }

}

try:
    from custom_datasets import CUSTOM_DATASETS_CONFIG

    DATASETS_CONFIG.update(CUSTOM_DATASETS_CONFIG)
except ImportError:
    pass


class TqdmUpTo(tqdm):
    """Provides `update_to(n)` which uses `tqdm.update(delta_n)`."""

    def update_to(self, b=1, bsize=1, tsize=None):
        """
        b  : int, optional
            Number of blocks transferred so far [default: 1].
        bsize  : int, optional
            Size of each block (in tqdm units) [default: 1].
        tsize  : int, optional
            Total size (in tqdm units). If [default: None] remains unchanged.
        """
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)  # will also set self.n = b * bsize


def pca_whitening(image, number_of_pc):
    shape = image.shape

    image = np.reshape(image, [shape[0] * shape[1], shape[2]])
    number_of_rows = shape[0]
    number_of_columns = shape[1]
    pca = PCA(n_components=number_of_pc)
    image = pca.fit_transform(image)
    pc_images = np.zeros(shape=(number_of_rows, number_of_columns, number_of_pc), dtype=np.float32)
    for i in range(number_of_pc):
        pc_images[:, :, i] = np.reshape(image[:, i], (number_of_rows, number_of_columns))

    return pc_images


def get_dataset(dataset_name, target_folder="./", datasets=DATASETS_CONFIG):
    """Gets the dataset specified by name and return the related components.
    Args:
        dataset_name: string with the name of the dataset
        target_folder (optional): folder to store the datasets, defaults to ./
        datasets (optional): dataset configuration dictionary, defaults to prebuilt one
    Returns:
        img: 3D hyperspectral image (WxHxB)
        gt: 2D int array of labels
        label_values: list of class names
        ignored_labels: list of int classes to ignore
        rgb_bands: int tuple that correspond to red, green and blue bands
    """
    palette = None

    if dataset_name not in datasets.keys():
        raise ValueError("{} dataset is unknown.".format(dataset_name))

    dataset = datasets[dataset_name]

    folder = os.path.join(str(target_folder), datasets[dataset_name].get("folder", dataset_name)) + os.sep
    if dataset.get("download", True):
        # Download the dataset if is not present
        if not os.path.isdir(folder):
            os.makedirs(folder)
        for url in datasets[dataset_name]["urls"]:
            # download the files
            filename = url.split("/")[-1]
            if not os.path.exists(folder + filename):
                with TqdmUpTo(
                    unit="B",
                    unit_scale=True,
                    miniters=1,
                    desc="Downloading {}".format(filename),
                ) as t:
                    urlretrieve(url, filename=folder + filename, reporthook=t.update_to)
    elif not os.path.isdir(folder):
        print("WARNING: {} is not downloadable.".format(dataset_name))

    def _load_first_existing_mat(folder_path, candidates):
        for filename in candidates:
            path = folder_path + filename
            if os.path.exists(path):
                return open_file(path), path
        raise FileNotFoundError(
            f"None of the expected Houston2018 files were found in {folder_path}: {candidates}"
        )

    def _first_existing_key(mat_obj, keys, path):
        for key in keys:
            if key in mat_obj:
                return mat_obj[key]
        available = [k for k in mat_obj.keys() if not str(k).startswith("__")]
        raise KeyError(f"None of keys {keys} found in {path}. Available keys: {available}")

    if dataset_name == 'Houston2013':

        # Load the image
        img1 = open_file(folder + 'houston_data.mat')['hsi'].astype(np.float32)
        rgb_bands = (59, 40, 23)
        # rgb_bands = (1, 2, 3)
        # img1 = pca_whitening(img1, number_of_pc=64)

        img2 = open_file(folder + 'houston_data.mat')['lidar'].astype(np.float32)
        img2 = np.expand_dims(img2, axis=2)    # (349, 1905) --> (349, 1905, 1)
        gt = open_file(folder + 'DFC2013_gt.mat')['DFC2013_gt']     # Here, the gt file is load for filtering NaN out and visualization.


        tmp = np.max(gt)
        T = np.min(gt)


        # normalization method 1: map to [0, 1]
        [m, n, l] = img1.shape
        # 归一化
        for i in range(l):
            minimal = img1[:, :, i].min()
            maximal = img1[:, :, i].max()
            img1[:, :, i] = (img1[:, :, i] - minimal) / (maximal - minimal)

        # 归一化
        minimal = img2.min()
        maximal = img2.max()
        img2 = (img2 - minimal) / (maximal - minimal)

        label_values = [
            "Unclassified",
            "Healthy grass",
            "Stressed grass",
            "Synthetic grass",
            "Trees",
            "Soil",
            "Water",
            "Residential",
            "Commercial",
            "Road",
            "Highway",
            "Railway",
            "Parking Lot 1",
            "Parking Lot 2",
            "Tennis Court",
            "Running Track"
        ]

        ignored_labels = [0]

    elif dataset_name == 'Houston2018':
        img1 = open_file(folder + 'houston_hsi.mat')['houston_hsi'].astype(np.float32)
        img2 = open_file(folder + 'houston_lidar.mat')['houston_lidar'].astype(np.float32)
        gt = open_file(folder + 'houston_gt.mat')['houston_gt']

        if img2.ndim == 2:
            img2 = np.expand_dims(img2, axis=2)
        rgb_bands = (40, 25, 10)

        [m, n, l] = img1.shape
        for i in range(l):
            minimal = img1[:, :, i].min()
            maximal = img1[:, :, i].max()
            if maximal > minimal:
                img1[:, :, i] = (img1[:, :, i] - minimal) / (maximal - minimal)

        minimal = img2.min()
        maximal = img2.max()
        if maximal > minimal:
            img2 = (img2 - minimal) / (maximal - minimal)

        label_values = [
            "Unclassified",
            "Healthy grass",
            "Stressed grass",
            "Artificial turf",
            "Evergreen trees",
            "Deciduous trees",
            "Bare earth",
            "Water",
            "Residential buildings",
            "Non-residential buildings",
            "Roads",
            "Sidewalks",
            "Crosswalks",
            "Major thoroughfares",
            "Highways",
            "Railways",
            "Paved parking lots",
            "Unpaved parking lots",
            "Cars",
            "Trains",
            "Stadium seats",
        ]

        ignored_labels = [0]

    elif dataset_name == "Trento":
        # Load the image
        img1 = open_file(folder + 'terento_hsi.mat')['HSI_data'].astype(np.float32)
        rgb_bands = (40, 20, 10)
        # img1 = pca_whitening(img1, number_of_pc=30)

        img2 = open_file(folder + 'terento_lidar.mat')['LiDAR_data'].astype(np.float32)
        img2 = np.expand_dims(img2, axis=2)  # (600, 166) --> (600, 166, 1)
        gt = open_file(folder + 'terento_gt.mat')['ground']     # Here, the gt file is load for filtering NaN out and visualization.


        # normalization method 1: map to [0, 1]
        [m, n, l] = img1.shape
        for i in range(l):
            minimal = img1[:, :, i].min()
            maximal = img1[:, :, i].max()
            img1[:, :, i] = (img1[:, :, i] - minimal) / (maximal - minimal)

        minimal = img2.min()
        maximal = img2.max()
        img2 = (img2 - minimal) / (maximal - minimal)

        label_values = [
            "Unclassified",
            "Apple trees",
            "Buildings",
            "Ground",
            "Wood",
            "Vineyard",
            "Roads"
        ]

        ignored_labels = [0]

    elif dataset_name == "Augsburg":

        # Load the image
        img1 = open_file(folder + 'data_HS_LR.mat')['data_HS_LR'].astype(np.float32)
        # img1 = open_file(folder + 'data_SAR_HR.mat')['data_SAR_HR'].astype(np.float32)
        # img1 = np.expand_dims(img1, axis=2)
        rgb_bands = (40, 20, 10)
        # img1 = pca_whitening(img1, number_of_pc=30)

        img2 = open_file(folder + 'data_DSM.mat')['data_DSM'].astype(np.float32)
        # img2 = open_file(folder + 'data_SAR_HR.mat')['data_SAR_HR'].astype(np.float32)

        img2 = np.expand_dims(img2, axis=2)  # (332, 485) --> (332, 485, 1)
        gt_test = open_file(folder + 'TestImage.mat')['TestImage']
        gt_train = open_file(folder + 'TrainImage.mat')['TrainImage']
        # gt = open_file(folder + 'gt.mat')['gt']    # Here, the gt file is load for filtering NaN out and visualization.
        gt = gt_train + gt_test
        tmp = np.max(gt)

        # normalization method 1: map to [0, 1]
        [m, n, l] = img1.shape
        for i in range(l):
            minimal = img1[:, :, i].min()
            maximal = img1[:, :, i].max()
            img1[:, :, i] = (img1[:, :, i] - minimal) / (maximal - minimal)

        minimal = img2.min()
        maximal = img2.max()
        img2 = (img2 - minimal) / (maximal - minimal)

        label_values = [
            "Unclassified",
            "Forest",
            "Residential Area",
            "Industrial Area",
            "Low Plants",
            "Allotment",
            "Commercial Area",
            "Water"
        ]

        ignored_labels = [0]

    elif dataset_name == "MUUFL":
        # Load the image
        img1 = open_file(folder + 'MUUFL.mat')['data'].astype(np.float32)
        rgb_bands = (40, 20, 10)

        img2 = open_file(folder + 'muufl_lidar.mat')['z'].astype(np.float32)
        # img2 = np.expand_dims(img2, axis=2)  # (600, 166) --> (600, 166, 1)
        gt = open_file(folder + 'MUUFL_gt.mat')['labels']   # Here, the gt file is load for filtering NaN out and visualization.

        tmp = np.max(gt)
        T = np.min(gt)
        # normalization method 1: map to [0, 1]
        [m, n, l] = img1.shape
        for i in range(l):
            minimal = img1[:, :, i].min()
            maximal = img1[:, :, i].max()
            img1[:, :, i] = (img1[:, :, i] - minimal) / (maximal - minimal)

        minimal = img2.min()
        maximal = img2.max()
        img2 = (img2 - minimal) / (maximal - minimal)

        print("label_max",gt.max())
        print("label_min", gt.min())

        label_values = [
            "Unclassified",
            "Tree",
            "Mostly grass",
            "Mixed ground surface",
            "Dirt and sand",
            "Road material ",
            "WaterWater",
            "Buildings shadow",
            "Building",
            "Sidewalk",
            "Yellow curb",
            "Cloth panels"
        ]

        ignored_labels = [0]

    elif dataset_name == "Berlin":
        # Load the image
        img1 = open_file(folder + 'data_HS_LR.mat')['data_HS_LR'].astype(np.float32)
        rgb_bands = (40, 20, 10)

        img2 = open_file(folder + 'data_SAR_HR.mat')['data_SAR_HR'].astype(np.float32)
        # img2 = np.expand_dims(img2, axis=2)  # (600, 166) --> (600, 166, 1)
        gt_1 = open_file(folder + 'TrainImage.mat')['TrainImage']     # Here, the gt file is load for filtering NaN out and visualization.
        gt_2 = open_file(folder + 'TestImage.mat')['TestImage']
        gt = gt_1 + gt_2


        # normalization method 1: map to [0, 1]
        [m, n, l] = img1.shape
        for i in range(l):
            minimal = img1[:, :, i].min()
            maximal = img1[:, :, i].max()
            img1[:, :, i] = (img1[:, :, i] - minimal) / (maximal - minimal)

        minimal = img2.min()
        maximal = img2.max()
        img2 = (img2 - minimal) / (maximal - minimal)

        print("label_max",gt.max())
        print("label_min", gt.min())

        label_values = [
            "Unclassified",
            "Forest",
            "Residential Area",
            "Industrial Area",
            "Low Plants",
            "Soil",
            "Allotment",
            "Commercial Area",
            "Water"
        ]

        ignored_labels = [0]

    else:
        # Custom dataset
        (
            img,
            gt,
            rgb_bands,
            ignored_labels,
            label_values,
            palette,
        ) = CUSTOM_DATASETS_CONFIG[dataset_name]["loader"](folder)

    # Filter NaN out
    nan_mask = np.isnan(img1.sum(axis=-1))
    if np.count_nonzero(nan_mask) > 0:
        print(
            "Warning: NaN have been found in the data. It is preferable to remove them beforehand. Learning on NaN data is disabled."
        )
    img1[nan_mask] = 0
    gt[nan_mask] = 0
    ignored_labels.append(0)

    ignored_labels = list(set(ignored_labels))

    # Normalization
    # img = np.asarray(img, dtype="float32")
    # img = (img - np.min(img)) / (np.max(img) - np.min(img))

    # the shapes of img1 and img2 are both (H, W, C)
    return img1, img2, gt, label_values, ignored_labels, rgb_bands, palette


class MultiModalX(torch.utils.data.Dataset):
    """ Generic class for a MultiModal Data """

    def __init__(self, data, data2, gt, is_replay=False, **hyperparams):
        """
        Args:
            data: The first modality (usually 3D hyperspectral image)
            data2: The second modality (usually LiDAR image)
            gt: 2D array of labels
            patch_size: int, size of the spatial neighbourhood
            center_pixel: bool, set to True to consider only the label of the
                          center pixel
            data_augmentation: bool, set to True to perform random flips
            supervision: 'full' or 'semi' supervised algorithms
            is_replay: 区分样本类别，是否是回放样本，正常都是false
        """
        super(MultiModalX, self).__init__()
        self.data = data
        self.data2 =data2
        self.label = gt
        self.name = hyperparams["dataset"]
        self.patch_size = hyperparams["patch_size"]
        self.ignored_labels = set(hyperparams["ignored_labels"])
        self.flip_augmentation = hyperparams["flip_augmentation"]
        self.radiation_augmentation = hyperparams["radiation_augmentation"]
        self.mixture_augmentation = hyperparams["mixture_augmentation"]
        self.center_pixel = hyperparams["center_pixel"]
        supervision = hyperparams["supervision"]
        # Fully supervised : use all pixels with label not ignored
        if supervision == "full":
            mask = np.ones_like(gt)
            for l in self.ignored_labels:
                mask[gt == l] = 0
        # Semi-supervised : use all pixels, except padding
        elif supervision == "semi":
            mask = np.ones_like(gt)
        if hyperparams.get('hsi_valid_mask') is not None:
            valid = np.asarray(hyperparams['hsi_valid_mask'], dtype=bool)
            if valid.shape != gt.shape:
                raise ValueError('HSI validity mask and GT have different shapes')
            mask[~valid] = 0
        x_pos, y_pos = np.nonzero(mask)
        p = self.patch_size // 2
        self.indices = np.array(
            [
                (x, y)
                for x, y in zip(x_pos, y_pos)
                if x > p and x < data.shape[0] - p and y > p and y < data.shape[1] - p
            ]
        )
        self.labels = [self.label[x, y] for x, y in self.indices]
        np.random.shuffle(self.indices)

        self.is_replay_dataset = is_replay

    @staticmethod
    def flip(*arrays):
        horizontal = np.random.random() > 0.5
        vertical = np.random.random() > 0.5
        if horizontal:
            arrays = [np.fliplr(arr) for arr in arrays]
        if vertical:
            arrays = [np.flipud(arr) for arr in arrays]
        return arrays

    @staticmethod
    def rotate(*arrays):
        rotate = np.random.random() > 0.5
        if rotate:
            angle = np.random.choice([1, 2, 3])
            arrays = [np.rot90(arr, k=angle) for arr in arrays]
        return arrays

    @staticmethod
    def radiation_noise(data, alpha_range=(0.9, 1.1), beta=1 / 25):
        alpha = np.random.uniform(*alpha_range)
        noise = np.random.normal(loc=0.0, scale=1.0, size=data.shape)
        return alpha * data + beta * noise

    def mixture_noise(self, data, label, beta=1 / 25):
        alpha1, alpha2 = np.random.uniform(0.01, 1.0, size=2)
        noise = np.random.normal(loc=0.0, scale=1.0, size=data.shape)
        data2 = np.zeros_like(data)
        for idx, value in np.ndenumerate(label):
            if value not in self.ignored_labels:
                l_indices = np.nonzero(self.labels == value)[0]
                l_indice = np.random.choice(l_indices)
                assert self.labels[l_indice] == value
                x, y = self.indices[l_indice]
                data2[idx] = self.data[x, y]
        return (alpha1 * data + alpha2 * data2) / (alpha1 + alpha2) + beta * noise

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.indices[i]
        x1, y1 = x - self.patch_size // 2, y - self.patch_size // 2
        x2, y2 = x1 + self.patch_size, y1 + self.patch_size

        data = self.data[x1:x2, y1:y2]
        data2 = self.data2[x1:x2, y1:y2]
        label = self.label[x1:x2, y1:y2]

        if self.flip_augmentation and self.patch_size > 1:
            # Perform data augmentation (only on 2D patches)
            if np.random.random() > 0.5:
                data, data2, label = self.flip(data, data2, label)
            else:
                data, data2, label = self.rotate(data, data2, label)
        if self.radiation_augmentation and np.random.random() < 0.1:
            data = self.radiation_noise(data)
        if self.mixture_augmentation and np.random.random() < 0.2:
            data = self.mixture_noise(data, label)

        # Copy the data into numpy arrays (PyTorch doesn't like numpy views)
        data = np.asarray(np.copy(data).transpose((2, 0, 1)), dtype="float32")
        data2 = np.asarray(np.copy(data2).transpose((2, 0, 1)), dtype="float32")
        label = np.asarray(np.copy(label), dtype="int64")

        # Load the data into PyTorch tensors
        data = torch.from_numpy(data)
        data2 = torch.from_numpy(data2)
        label = torch.from_numpy(label)
        # Extract the center label if needed
        if self.center_pixel and self.patch_size > 1:
            label = label[self.patch_size // 2, self.patch_size // 2]
        # Remove unused dimensions when we work with invidual spectrums
        elif self.patch_size == 1:
            data = data[:, 0, 0]
            data2 = data2[:, 0, 0]
            label = label[0, 0]

        return data, data2, label


class PretrainDataset(torch.utils.data.Dataset):
    """
    一个专门用于自监督预训练的Dataset类。
    它只加载图像数据 (HSI, LiDAR)，忽略所有标签。
    """

    def __init__(self, hsi_cube, lidar_cube, gt, patch_size):
        """
        初始化自监督预训练数据集。

        Args:
            hsi_cube (np.array): 完整的 HSI 数据立方体。
            lidar_cube (np.array): 完整的 LiDAR 数据立方体。
            gt (np.array): 地面真实标签图，用于确定哪些像素是有效样本。
            patch_size (int): 图像块的边长 (例如 11)。
        """
        super().__init__()
        self.hsi_cube = hsi_cube
        self.lidar_cube = lidar_cube
        self.patch_size = patch_size

        # --- 核心逻辑：找到所有非背景像素的坐标 ---
        # 从 gt 中提取带标签像素作为训练样本
        # 忽略标签为0的背景像素
        non_zero_indices = np.nonzero(gt)

        # 将坐标转换为 (row, col) 元组的列表
        all_coords = list(zip(*non_zero_indices))

        # --- 边界处理 ---
        # 仅选择能够提取完整 patch 的中心点
        pad_width = self.patch_size // 2
        height, width = gt.shape

        self.indices = [
            (r, c) for r, c in all_coords
            if r >= pad_width and r < height - pad_width and
               c >= pad_width and c < width - pad_width
        ]

        # 打印信息
        print(f"PretrainDataset initialized. Found {len(self.indices)} valid samples.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # 1. 根据索引从列表中获取中心点坐标
        r, c = self.indices[idx]

        # 2. 计算切片的起始和结束坐标
        r_start, c_start = r - self.patch_size // 2, c - self.patch_size // 2
        r_end, c_end = r_start + self.patch_size, c_start + self.patch_size

        # 3. 从完整的数据立方体上即时切片，生成图像块
        hsi_patch = self.hsi_cube[r_start:r_end, c_start:c_end, :]
        lidar_patch = self.lidar_cube[r_start:r_end, c_start:c_end, :]

        # 4. 转换为 PyTorch Tensors 并返回
        #    注意: PyTorch 需要 (C, H, W) 格式，所以需要调换轴 (transpose)
        #    np.copy() 为张量转换创建独立的内存副本。
        hsi_patch_tensor = torch.from_numpy(np.copy(hsi_patch).transpose((2, 0, 1))).float()
        lidar_patch_tensor = torch.from_numpy(np.copy(lidar_patch).transpose((2, 0, 1))).float()

        # 只返回两种模态的数据，不返回标签
        return hsi_patch_tensor, lidar_patch_tensor

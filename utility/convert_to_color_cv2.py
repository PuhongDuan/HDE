import numpy as np
import torch



def convert_to_color_cv2(pred, dataset_name):
    """
    将分类预测结果转换为伪彩色图像

    参数:
        pred: [H, W] 的 numpy array 或 Tensor，内容为类别索引
        dataset_name: 数据集名称，支持 'IndianPines', 'PaviaU', 'Houston'

    返回:
        伪彩色图像 [H, W, 3]，uint8 类型
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()

    if dataset_name in ('Dizhi6', 'Dizhi7'):
        from dizhi_data import COLORS
        return COLORS[np.asarray(pred, dtype=np.int64)]
    DATASET_PALETTES = {
        "Houston2013": np.array([
            [0, 0, 0],           # 0 Background
            [0, 153, 0],  # 1 Healthy grass  ok
            [3, 100, 3],  # 2 Stressed grass  ok
            [78, 95, 72],  # 3 Synthetic grass
            [16, 55, 11],  # 4 Tree   ok
            [131, 72, 42],  # 5 Soil
            [90, 178, 198],  # 6 Water  0 4 118 ok
            [186, 66, 65],  # 7 Residential (White) ok
            [193, 194, 189],  # 8 Commercial  ok
            [119, 102, 86],  # 9 Road   ok
            [26, 24, 26],  # 10 Highway   ok
            [5, 3, 146],  # 11 Railway  ok
            [203, 167, 131],  # 12 Parking Lot 1  ok
            [182, 134, 73],  # 13 Parking Lot 2  ok
            [254, 137, 163],  # 14 Tennis Court   ok
            [185, 222, 82],  # 15 Running Track   ok
        ], dtype=np.uint8),
        "Houston2018": np.array([
            [0, 0, 0],        # 0 Background
            [0, 153, 0],      # 1 Healthy grass
            [80, 180, 60],    # 2 Stressed grass
            [60, 220, 120],   # 3 Artificial turf
            [16, 80, 16],     # 4 Evergreen trees
            [48, 120, 38],    # 5 Deciduous trees
            [150, 100, 60],   # 6 Bare earth
            [80, 180, 210],   # 7 Water
            [210, 80, 80],    # 8 Residential buildings
            [190, 190, 190],  # 9 Non-residential buildings
            [120, 105, 90],   # 10 Roads
            [210, 190, 160],  # 11 Sidewalks
            [255, 255, 255],  # 12 Crosswalks
            [90, 90, 90],     # 13 Major thoroughfares
            [30, 30, 30],     # 14 Highways
            [20, 20, 150],    # 15 Railways
            [205, 165, 120],  # 16 Paved parking lots
            [180, 130, 70],   # 17 Unpaved parking lots
            [255, 70, 70],    # 18 Cars
            [90, 20, 170],    # 19 Trains
            [185, 220, 80],   # 20 Stadium seats
        ], dtype=np.uint8),
        "MUUFL":  np.array([
            [0, 0, 0],         # 0: Background
            [0, 255, 0],       # 1: Grass-healthy
            [180, 255, 100],   # 2: Grass-stressed
            [0, 128, 0],       # 3: Tree
            [160, 82, 45],     # 4: Soil
            [0, 0, 255],       # 5: Water
            [192, 192, 192],   # 6: Residential
            [255, 0, 0],       # 7: Commercial
            [96, 96, 96],      # 8: Road
            [255, 255, 0],     # 9: Highway
            [128, 0, 128],     # 10: Railway
            [255, 165, 0],     # 11: Sidewalk
        ], dtype=np.uint8),
        "Trento": np.array([
            [0, 0, 0],  # 0: Background
            [1, 254, 1],  # 1: Apple Trees
            [164, 255, 4],  # 2: Buildings
            [44, 140, 97],  # 3: Ground
            [1, 140, 0],  # 4: Woods
            [0, 70, 0],  # 5: Vineyard
            [158, 83, 44],  # 6: Roads
        ], dtype=np.uint8),
        # "Augsburg": np.array([
        #     [0, 0, 0],  # 0: Background
        #     [182, 213, 60],  # 1: Commercial Area
        #     [105, 204, 225],  # 2: Low Plants
        #     [128, 201, 148],  # 3: Allotment
        #     [250, 237, 9],  # 4: Water
        #     [66, 93, 172],  # 5: Forest
        #     [83, 135, 100],  # 6: Industrial area
        #     [242, 138, 4],  # 7: Residual area
        # ], dtype=np.uint8),
        "Augsburg": np.array([
            [0, 0, 0],  # 0: Background
            [66, 93, 172],  # 1: Forest
            [242, 138, 4],  # 2: Residual area
            [83, 135, 100],  # 3: Industrial area
            [105, 204, 225],  # 4: Low Plants
            [128, 201, 148],  # 5: Allotment
            [182, 213, 60],  # 6: Commercial Area
            [250, 237, 9],  # 7: Water
        ], dtype=np.uint8),
        "Berlin": np.array([
            [0, 0, 0],  # 0: Background
            [66, 93, 172],  # 1: Forest
            [242, 138, 4],  # 2: Residential Area
            [83, 135, 100],  # 3: Industrial Area
            [105, 204, 225],  # 4: Low Plants
            [160, 82, 45],  # 5: Soil
            [128, 201, 148],  # 6: Allotment
            [182, 213, 60],  # 7: Commercial Area
            [250, 237, 9],  # 8: Water
        ], dtype=np.uint8)
    }

    if dataset_name not in DATASET_PALETTES:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Please add palette.")

    palette = DATASET_PALETTES[dataset_name]

    if pred.max() >= len(palette):
        raise ValueError(f"Label index {pred.max()} exceeds palette size {len(palette)}.")

    return palette[pred.astype(np.uint8)].astype(np.uint8)

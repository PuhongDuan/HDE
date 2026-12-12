import torch
import numpy as np


def data_split(slice_size, image, label):
    c = image.shape[0]
    h = image.shape[1]
    w = image.shape[2]

    point_id = []

    image_ex = torch.full([c, h + slice_size - 1, w + slice_size - 1], 0.)  # 扩展后的高光谱图像
    image_ex[:, (slice_size - 1) // 2:(slice_size - 1) // 2 + h,
             (slice_size - 1) // 2:(slice_size - 1) // 2 + w] = image

    image_slice = torch.full([h * w, c, slice_size, slice_size], 0.)  # 高光谱图像数据的切片
    label_slice = torch.full([h * w], 0)
    a = 0
    for i in range(h):
        for j in range(w):
            a = a + 1
            image_slice[a - 1] = image_ex[:, i: i + slice_size, j: j + slice_size]
            if label is not None:
                label_slice[a - 1] = label[i, j]
                point_id.append([i, j])
    point_id = torch.tensor(point_id)
    return image_slice, label_slice, point_id


def data_split_dual_branch(input, gt_image, patch_size):
    """
    (双模态) 通过滑动窗口为整张图的所有像素提取图像块。
    """
    print("\n--- Step B: Performing full data split (sliding window) ---")
    h, w, c= input.shape
    point_id = []


    pad_width = patch_size // 2

    padded_input = np.pad(input, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), 'constant')

    num_total_pixels = h * w

    print(f"Allocating memory for {num_total_pixels} total patches. This may take a while...")
    input_slices = np.zeros((num_total_pixels, patch_size, patch_size, c), dtype=np.float32)
    label_slice = np.zeros(h * w)

    # 提取所有像素的图像块
    idx = 0
    for r in range(h):
        for c in range(w):
            input_slices[idx] = padded_input[r:r + patch_size, c:c + patch_size, :]
            if gt_image is not None:
                label_slice[idx] = gt_image[r, c]
                point_id.append([r, c])
            idx += 1
    point_id = torch.tensor(point_id)
    print("Full data split complete.")
    return input_slices, label_slice, point_id



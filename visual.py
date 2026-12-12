import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.manifold import TSNE


def visualize_features(
        features: torch.Tensor,
        labels: torch.Tensor,
        title: str = "Feature Visualization",
        save_path: str = None,
        palette: str = "viridis",
        tsne_perplexity: int = 30,
        show_plot: bool = True
):
    """
    一个的通用函数，用于使用 t-SNE 可视化高维特征。
    原型可以作为普通特征的一部分传入。

    Args:
        features (torch.Tensor): 需要可视化的特征张量，形状为 [num_samples, feature_dim]。
        labels (torch.Tensor): 每个特征样本对应的类别标签，形状为 [num_samples]。
        title (str, optional): 图像的标题。
        save_path (str, optional): 如果提供，则将图像保存到此路径。
        palette (str, optional): Seaborn调色板名称。
        tsne_perplexity (int, optional): t-SNE的perplexity参数。
        show_plot (bool, optional): 是否在屏幕上显示图像。
    """
    print(f"开始可视化: {title}...")

    # 1. --- 数据准备 ---
    features_np = features.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    # 2. --- t-SNE 降维 ---
    n_samples = features_np.shape[0]
    perplexity = min(tsne_perplexity, n_samples - 1)
    if perplexity <= 0:
        print("样本数量不足，无法进行t-SNE可视化。")
        return

    print(f"正在使用 t-SNE (n_samples={n_samples}, perplexity={perplexity}) 进行降维...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000, init='pca', learning_rate='auto')
    features_2d = tsne.fit_transform(features_np)

    # 3. --- 创建 DataFrame 以便绘图 ---
    df = pd.DataFrame()
    df["t-SNE-1"] = features_2d[:, 0]
    df["t-SNE-2"] = features_2d[:, 1]
    df["Label"] = labels_np

    # 4. --- 使用 Seaborn 和 Matplotlib 绘图 ---
    plt.figure(figsize=(16, 12))

    ax = sns.scatterplot(
        x="t-SNE-1", y="t-SNE-2",
        hue="Label",
        palette=sns.color_palette(palette, n_colors=len(np.unique(labels_np))),
        data=df,
        legend="full",
        s=50,  # 点的大小
        alpha=0.8
    )

    # 美化图像
    plt.title(title, fontsize=20)
    plt.xlabel("t-SNE Dimension 1", fontsize=14)
    plt.ylabel("t-SNE Dimension 2", fontsize=14)
    ax.legend(loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    # 5. --- 显示和保存 ---
    if save_path:
        print(f"图像已保存到: {save_path}")
        plt.savefig(save_path, bbox_inches='tight')

    if show_plot:
        plt.show()

    plt.close()
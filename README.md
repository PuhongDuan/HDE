# HDE: Hierarchical Domain Expert

### [Rehearsal-Free Multimodal Remote Sensing Continual Classification](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11819901)

**[Puhong Duan](https://scholar.google.ch/citations?hl=en&user=IYUlx_8AAAAJ&view_op=list_works&sortby=pubdate), Lulu Shi,  [Xudong Kang](https://scholar.google.ch/citations?user=5XOeLZYAAAAJ&hl=en), and Shutao Li**

**IEEE Geoscience and Remote Sensing Magazine, DOI: 2026, 10.1109/MGRS.2026.3744246.**

###   🌱Abstract
> Multimodal remote sensing continual classification aims to incrementally learn discriminative representations from heterogeneous modalities for land cover classification while mitigating catastrophic forgetting. Existing methods either rely on replay buffers or organize task-specific adaptation modules in a flat manner, which limits their applicability under rehearsal-free constraints and fails to explicitly model the relationships among remote sensing categories. To address these issues, we propose a hierarchical domain expert (HDE) framework for rehearsal-free multimodal remote sensing continual classification. Specifically, a shared multimodal backbone is first trained on the base task and then frozen to avoid representation drift. On this basis, we design a large language model (LLM)-guided domain expert construction (LDC) strategy to organize lightweight experts in a structured hierarchy. When new classes are introduced, their semantic descriptions are compared with those of existing experts, enabling the model to either inherit knowledge from related parent experts or establish new root experts for novel domains. Furthermore, we propose a prototype-weighted expert path aggregation (PEPA) method, which adaptively aggregates the responses of parent and child experts according to class prototype similarities. Extensive experiments on five public datasets and a large-scale self-constructed dataset demonstrate that the proposed method consistently outperforms existing approaches in classification performance.

### 🧩 Overall
<div align="center">
  <img src="a.png" alt="Architecture" width="80%">
</div>

Training reads local `llm_priors/*.json` files and does not require an online LLM service or API key. The supplied Dizhi priors use manually specified domain groups.

## Installation

The `grsm_forest` environment uses Python 3.10, PyTorch 2.5.1, Torchvision 0.20.1, and CUDA 11.8. From the repository root:

```bash
conda create -n grsm_forest python=3.10 -y
conda activate grsm_forest
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

If the environment already exists, activate it with `conda activate grsm_forest`. The PyTorch command follows the [official installation instructions](https://pytorch.org/get-started/previous-versions/#v251). The dependencies include `imagecodecs` for compressed Hunan SAR GeoTIFF files.

## Datasets

| Dataset in the paper | Command-line name | Modalities | Classes | New classes per task |
| --- | --- | --- | ---: | --- |
| Houston 2013 | `Houston2013` | HSI + LiDAR | 15 | 8 + 4 + 3 |
| Trento | `Trento` | HSI + LiDAR | 6 | 3 + 2 + 1 |
| MUUFL | `MUUFL` | HSI + LiDAR | 11 | 7 + 2 + 2 |
| Augsburg | `Augsburg` | HSI + DSM | 7 | 4 + 2 + 1 |
| Berlin | `Berlin` | HSI + SAR | 8 | 4 + 2 + 2 |
| Hunan | **`Dizhi7`** | HSI + SAR | **7** | **4 + 2 + 1** |

**Use `--dataset Dizhi7` for the paper's seven-class Hunan experiment.** The `Hunan` alias and the default when `--dataset` is omitted both select the six-class `Dizhi6` configuration. The code also supports `Houston2018` (20 classes, 11 + 3 + 3 + 3 tasks), which is outside the paper's six-dataset evaluation. Dataset arguments are case-insensitive.

### MATLAB datasets

Place each dataset under `Datasets/raw/<dataset-name>/`. File names and MATLAB keys are case-sensitive; each entry below is written as `file: key`.

| Dataset directory | Files and MATLAB keys |
| --- | --- |
| `Houston2013` | `houston_data.mat: hsi, lidar`; `DFC2013_gt.mat: DFC2013_gt` |
| `Trento` | `terento_hsi.mat: HSI_data`; `terento_lidar.mat: LiDAR_data`; `terento_gt.mat: ground` |
| `MUUFL` | `MUUFL.mat: data`; `muufl_lidar.mat: z`; `MUUFL_gt.mat: labels` |
| `Augsburg` | `data_HS_LR.mat: data_HS_LR`; `data_DSM.mat: data_DSM`; `TrainImage.mat: TrainImage`; `TestImage.mat: TestImage` |
| `Berlin` | `data_HS_LR.mat: data_HS_LR`; `data_SAR_HR.mat: data_SAR_HR`; `TrainImage.mat: TrainImage`; `TestImage.mat: TestImage` |
| `Houston2018` | `houston_hsi.mat: houston_hsi`; `houston_lidar.mat: houston_lidar`; `houston_gt.mat: houston_gt` |

HSI arrays use height × width × bands. All modalities and labels must be spatially aligned. Background is `0`, and foreground labels are `1..C`. The Augsburg and Berlin loaders combine `TrainImage` and `TestImage` before sampling. Use `--folder` to select a different parent directory; the loader appends the dataset name.

### Hunan GeoTIFFs

```text
Datasets/
├── Dizhi7/
│   ├── dizhi1.tif
│   ├── sar.tif
│   └── GT.tif
└── Dizhi6/
    ├── dizhi1.tif
    ├── sar.tif
    └── GT.tif
```

The prepared Hunan images contain 4,151 × 4,072 pixels. `dizhi1.tif` contains 16 HSI bands, `sar.tif` stores three SAR bands, and `GT.tif` is a single-band label image. The files must share the same grid and georeferencing. Use `--hsi`, `--sar`, and `--gt` for other file locations.

The seven foreground labels are **1 Farmland, 2 Forest, 3 Residential, 4 Industrial, 5 Water, 6 Bare soil, and 7 Road**; label `0` is background. Use the GT corresponding to the selected six- or seven-class configuration.

## Usage

All datasets use `main.py`. Inspect the available configurations with:

```bash
python main.py --list-datasets
python main.py --dataset Dizhi7 --help
python main.py --dataset Dizhi7 --dry-run
```

`--dry-run` prints the configuration without loading images or starting training. To check the Hunan inputs and save input visualizations:

```bash
python main.py --dataset Dizhi7 --check-data
```

### Public benchmarks

Start Visdom in a separate terminal:

```bash
python -m visdom.server
```

Run training:

```bash
python main.py --dataset Houston2013 \
    --model CLIP_Pro \
    --patch_size 11 \
    --epoch 300 \
    --training_sample 100 \
    --batch_size 64 \
    --lr 0.0005 \
    --masking_ratio 0.8 \
    --pretrain_lr 0.0005 \
    --pretrained_encoder_fold ./pretrain_model/paper_patch11 \
    --pretrain_epochs 100 \
    --do_pretrain \
    --cuda 0
```

`HDE` is the method name; its command-line model identifier is `CLIP_Pro`. Replace `Houston2013` with `Trento`, `MUUFL`, `Augsburg`, or `Berlin` to select the corresponding dataset and task schedule.

### Seven-class Hunan

```bash
python main.py --dataset Dizhi7 \
    --model CLIP_Pro \
    --patch_size 11 \
    --epoch 300 \
    --training_sample 100 \
    --test-per-class 2000 \
    --batch_size 64 \
    --lr 0.0005 \
    --sar-bands 1 2 \
    --masking_ratio 0.8 \
    --pretrain_lr 0.0005 \
    --pretrained_encoder_fold ./pretrain_model/paper_patch11 \
    --pretrain_epochs 100 \
    --do_pretrain \
    --cuda 0
```

`--sar-bands 1 2` selects the prepared VV/VH pair using one-based band indices. Without this option, the loader uses all three stored SAR bands. Hunan visualizations are saved directly and do not require Visdom.

The Hunan example caps testing at 2,000 samples per class, whereas the paper describes testing on the remaining labels. A larger `--test-per-class` selects more eligible samples, subject to valid-footprint and patch-border filtering. The CLI defaults also vary by dataset: for example, Houston2013 defaults to a 13 × 13 patch, Trento to 200 epochs, and Dizhi to a 3 × 3 patch with pretraining disabled. The examples explicitly set the paper's 11 × 11 patch, 300 epochs, and pretraining parameters. Match the data split and preprocessing as well when comparing with the reported results.

### Parameters

| Parameter | Description |
| --- | --- |
| `--dataset` | Dataset name |
| `--folder` | Parent directory for standard MATLAB datasets |
| `--hsi`, `--sar`, `--gt` | Hunan GeoTIFF paths |
| `--tasks` | Class groups, e.g. `'1,2,3,4;5,6;7'` |
| `--epoch`, `--batch_size`, `--lr` | Training settings |
| `--patch_size` | Odd spatial patch width |
| `--training_sample` | Training samples per class in fixed sampling mode |
| `--test-per-class` | Hunan test-sample cap per class |
| `--do_pretrain` / `--no-pretrain` | Enable or skip training of missing pretraining weights |
| `--pretrained_encoder_fold` | Directory for pretrained encoders |
| `--cuda` | GPU index; `-1` selects CPU |
| `--output` | Experiment output directory |

Existing encoders are loaded even with `--no-pretrain`. The examples use a separate `paper_patch11` directory to avoid loading weights trained with a different patch size. Select another new directory for a fresh pretraining run. Experiment results are saved under `results/<dataset>/`.

## Results

Final-task results reported in Table 2 of the accepted manuscript:

| Dataset | OA (%) | AA (%) | Kappa × 100 |
| --- | ---: | ---: | ---: |
| Houston 2013 | 83.65 | 86.21 | 82.35 |
| Trento | 96.84 | 94.48 | 95.76 |
| MUUFL | 78.47 | 78.59 | 72.66 |
| Augsburg | 76.37 | 69.20 | 69.06 |
| Berlin | 76.70 | 66.05 | 65.40 |
| Hunan, seven classes | 91.41 | 89.28 | 89.75 |

## Code Structure

```text
main.py                    Command-line entry point
experiments/               Dataset configuration and training dispatch
model/                     Multimodal backbone and adapters
expert_forest.py           Expert hierarchy and path aggregation
prototype_handler.py       Shared-space and expert-space prototypes
model_utils.py             Training, evaluation, and result export
datasets.py                MATLAB dataset loaders
dizhi_data.py              GeoTIFF loading and label splitting
dizhi_training.py          GeoTIFF continual-learning pipeline
diffusion/                 Self-supervised pretraining utilities
llm_priors/                Class and domain priors
```

## Citation

The article is accepted and has not yet been formally published. DOI: **10.1109/MGRS.2026.3744246**. The BibTeX entry is also available in [citation.bib](citation.bib).

```bibtex
@article{duan_hde,
  author  = {Duan, Puhong and Shi, Lulu and Kang, Xudong and Li, Shutao},
  title   = {Hierarchical Domain Expert: Rehearsal-Free Multimodal Remote Sensing Continual Classification},
  journal = {IEEE Geoscience and Remote Sensing Magazine},
  doi     = {10.1109/MGRS.2026.3744246},
  note    = {Accepted for publication}
}
```

## Acknowledgments

This project uses utilities from OpenAI's [GLIDE](https://github.com/openai/glide-text2im), [guided-diffusion](https://github.com/openai/guided-diffusion), [improved-diffusion](https://github.com/openai/improved-diffusion), and [CLIP](https://github.com/openai/CLIP).

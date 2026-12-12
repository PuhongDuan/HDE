"""Dataset-specific settings, without importing training dependencies."""

from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "Dizhi6"

COMMON_DEFAULTS = {
    "model": "CLIP_Pro",
    "folder": str(PROJECT_ROOT / "Datasets" / "raw"),
    "local_clip_path": str(PROJECT_ROOT / "model" / "clip_models"),
    "pretrained_encoder_fold": str(PROJECT_ROOT / "pretrain_model"),
    "output": str(PROJECT_ROOT / "results"),
    "cuda": 0,
    "runs": 1,
    "seed": 2,
    "train_val_split": 0.5,
    "training_sample": 100,
    "sampling_mode": "fixed",
    "epoch": 300,
    "patch_size": 3,
    "lr": 5e-4,
    "lr_backbone": 0.0,
    "lr_prompt": 5e-4,
    "batch_size": 64,
    "test_stride": 1,
    "num_workers": 4,
    "memory_size_per_class": 2,
    "vit_dim": 128,
    "vit_depth": 4,
    "vit_mlp_dim": 128,
    "vit_heads": 8,
    "embedding_dim": 512,
    "do_pretrain": True,
    "masking_ratio": 0.75,
    "decoder_dim": 128,
    "decoder_depth": 2,
    "decoder_heads": 4,
    "decoder_mlp_dim": 256,
    "pretrain_lr": 5e-4,
    "pretrain_epochs": 100,
    "lambda_cross": 0.1,
}


def _spec(name, nclasses, tasks, runner="standard", **overrides):
    defaults = dict(COMMON_DEFAULTS)
    defaults.update(overrides)
    if runner == "dizhi":
        data_dir = PROJECT_ROOT / "Datasets" / name
        defaults.update(
            hsi=str(data_dir / "dizhi1.tif"),
            sar=str(data_dir / "sar.tif"),
            gt=str(data_dir / "GT.tif"),
            test_per_class=2000,
            figure_hsi_bands=[16, 8, 3],
            figure_sar_bands=[1, 2],
            figure_sar_units="db",
        )
    return {
        "runner": runner,
        "nclasses": nclasses,
        "tasks": {index + 1: list(labels) for index, labels in enumerate(tasks)},
        "defaults": defaults,
    }


DATASETS = {
    "Augsburg": _spec("Augsburg", 7, [[1, 2, 3, 4], [5, 6], [7]]),
    "Berlin": _spec(
        "Berlin", 8, [[1, 2, 3, 4], [5, 6], [7, 8]], pretrain_lr=1e-4
    ),
    "Houston2013": _spec(
        "Houston2013", 15,
        [range(1, 9), range(9, 13), range(13, 16)],
        patch_size=13, masking_ratio=0.8,
    ),
    "Houston2018": _spec(
        "Houston2018", 20,
        [range(1, 12), [12, 13, 14], [15, 16, 17], [18, 19, 20]],
        patch_size=11, masking_ratio=0.8,
    ),
    "MUUFL": _spec(
        "MUUFL", 11, [range(1, 8), [8, 9], [10, 11]],
        patch_size=11, masking_ratio=0.8,
    ),
    "Trento": _spec(
        "Trento", 6, [[1, 2, 3], [4, 5], [6]],
        epoch=200, patch_size=11, memory_size_per_class=5, masking_ratio=0.8,
    ),
    "Dizhi6": _spec(
        "Dizhi6", 6, [[1, 2, 3, 4], [5], [6]], runner="dizhi",
        do_pretrain=False, pretrain_lr=1e-4, num_workers=0,
    ),
    "Dizhi7": _spec(
        "Dizhi7", 7, [[1, 2, 3, 4], [5, 6], [7]], runner="dizhi",
        do_pretrain=False, pretrain_lr=1e-4, num_workers=0,
    ),
}

ALIASES = {name.casefold(): name for name in DATASETS}
ALIASES["hunan"] = "Dizhi6"


def canonical_dataset(value):
    """Resolve a dataset name or alias; matching is case-insensitive."""
    try:
        return ALIASES[value.strip().casefold()]
    except (AttributeError, KeyError):
        raise ValueError(
            "Unknown dataset {!r}; choose {} (Hunan is an alias for Dizhi6).".format(
                value, ", ".join(DATASETS)
            )
        ) from None


def get_dataset_config(dataset):
    """Return an independent copy so parser defaults cannot mutate the registry."""
    return deepcopy(DATASETS[canonical_dataset(dataset)])


def tasks_to_string(tasks):
    return ";".join(
        ",".join(str(label) for label in tasks[index]) for index in sorted(tasks)
    )

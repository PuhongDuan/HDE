"""Shared argument parsing; help and configuration inspection use only stdlib."""

import argparse
import math
import os
from pathlib import Path

from .config import (
    DATASETS,
    DEFAULT_DATASET,
    canonical_dataset,
    get_dataset_config,
    tasks_to_string,
)


def _dataset_name(value):
    try:
        return canonical_dataset(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _boolean(value):
    if isinstance(value, bool):
        return value
    normalized = value.casefold()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Expected True or False.")


def _add(group, option, **kwargs):
    # Accept both underscore and hyphen option spellings.
    options = [option]
    alternate = option.replace("_", "-")
    if alternate != option:
        options.append(alternate)
    return group.add_argument(*options, **kwargs)


def build_parser(dataset=DEFAULT_DATASET):
    dataset = canonical_dataset(dataset)
    spec = get_dataset_config(dataset)
    parser = argparse.ArgumentParser(
        description="Run multimodal continual learning by dataset name.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", type=_dataset_name, choices=list(DATASETS), default=dataset,
        help="Dataset name, case-insensitive; Hunan selects Dizhi6.",
    )
    parser.add_argument("--list-datasets", action="store_true", help="List datasets and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved configuration without loading data or training libraries.")
    parser.add_argument("--model", type=str, help="Model name.")
    parser.add_argument("--folder", type=str, help="Root containing standard dataset directories.")
    _add(parser, "--local_clip_path", type=str, help="Offline CLIP model directory.")
    parser.add_argument("--output", type=str, help="Base output directory; runners create a dataset/run subdirectory.")
    parser.add_argument("--cuda", type=int, help="CUDA device index; -1 selects CPU.")
    parser.add_argument("--runs", type=int, help="Number of independent runs.")
    parser.add_argument("--restore", type=str, default=None, help="Optional initialization checkpoint.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--download", type=_dataset_name, nargs="+", choices=list(DATASETS), default=None, help="Download the selected standard datasets and exit.")
    _add(parser, "--with_exploration", action="store_true", help="Display spectral exploration.")

    data = parser.add_argument_group("Dataset and sampling")
    _add(data, "--train_val_split", type=float, help="Fraction used for training versus validation.")
    _add(data, "--training_sample", type=float, help="Training samples per class in fixed mode; a fraction is also accepted for standard datasets.")
    _add(data, "--sampling_mode", choices=["fixed", "random", "disjoint"], help="Label sampling strategy.")
    _add(data, "--train_set", type=str, default=None, help="Optional training ground-truth file.")
    _add(data, "--test_set", type=str, default=None, help="Optional test ground-truth file.")

    training = parser.add_argument_group("Training")
    training.add_argument("--epoch", type=int, help="Training epochs per incremental session.")
    _add(training, "--patch_size", type=int, help="Odd spatial neighborhood width.")
    training.add_argument("--lr", type=float, help="Learning rate.")
    _add(training, "--lr_backbone", type=float, help="Backbone learning rate.")
    _add(training, "--lr_prompt", type=float, help="Prompt/classifier learning rate.")
    _add(training, "--class_balancing", action="store_true", help="Use class-balancing weights when supported.")
    _add(training, "--batch_size", type=int, help="Training batch size.")
    _add(training, "--test_stride", type=int, help="Sliding-window inference stride.")
    _add(training, "--num_workers", type=int, help="Pretraining DataLoader worker processes; supervised loaders use a single process.")

    augmentation = parser.add_argument_group("Data augmentation")
    _add(augmentation, "--flip_augmentation", action="store_true", help="Random spatial flips.")
    _add(augmentation, "--radiation_augmentation", action="store_true", help="Random illumination noise.")
    _add(augmentation, "--mixture_augmentation", action="store_true", help="Random spectral mixtures where supported.")

    continual = parser.add_argument_group("Continual learning")
    _add(continual, "--memory_size_per_class", type=int, help="Replay buffer size for supported methods; unused by HDE.")
    continual.add_argument("--tasks", default=tasks_to_string(spec["tasks"]), help="Class groups, e.g. '1,2,3,4;5;6'; each class must occur once.")
    _add(continual, "--num_tasks", type=int, default=None, help="Optional compatibility check; otherwise derived from --tasks.")

    visual = parser.add_argument_group("Visual branch")
    for name in ("vit_dim", "vit_depth", "vit_mlp_dim", "vit_heads", "embedding_dim"):
        _add(visual, "--" + name, type=int, help=name.replace("_", " ") + ".")

    pretrain = parser.add_argument_group("Pretraining")
    _add(pretrain, "--do_pretrain", nargs="?", const=True, type=_boolean, help="Enable pretraining; accepts an optional True/False value.")
    pretrain.add_argument("--no-pretrain", dest="do_pretrain", action="store_false", help="Skip encoder pretraining; existing weights are still loaded.")
    _add(pretrain, "--pretrained_encoder_fold", type=str, help="Directory for pretrained encoder weights.")
    _add(pretrain, "--masking_ratio", type=float, help="Pretraining masking ratio.")
    for name in ("decoder_dim", "decoder_depth", "decoder_heads", "decoder_mlp_dim", "pretrain_epochs"):
        _add(pretrain, "--" + name, type=int, help=name.replace("_", " ") + ".")
    _add(pretrain, "--pretrain_lr", type=float, help="Pretraining learning rate.")
    _add(pretrain, "--lambda_cross", type=float, help="Cross-modal loss weight.")

    if spec["runner"] == "dizhi":
        dizhi = parser.add_argument_group("Dizhi GeoTIFF data and figures")
        dizhi.add_argument("--hsi", help="HSI GeoTIFF.")
        dizhi.add_argument("--sar", help="Aligned SAR GeoTIFF.")
        dizhi.add_argument("--gt", help="Ground-truth GeoTIFF.")
        dizhi.add_argument("--sar-bands", nargs="+", type=int, default=None, help="One-based SAR band indices; all bands by default.")
        dizhi.add_argument("--test-per-class", type=int, help="Maximum test samples per class.")
        dizhi.add_argument("--task-maps", action="store_true", help="Export each incremental task prediction map.")
        dizhi.add_argument("--figure-hsi-bands", nargs=3, type=int, help="Three one-based HSI indices for RGB figures.")
        dizhi.add_argument("--figure-sar-bands", nargs=2, type=int, help="Original TIFF VV/VH indices for figures.")
        dizhi.add_argument("--figure-sar-units", choices=["db", "linear"], help="Original SAR value units.")
        dizhi.add_argument("--check-data", action="store_true", help="Validate data and export input figures without training.")

    parser.set_defaults(**spec["defaults"])
    return parser


def _parse_tasks(value, nclasses, parser):
    try:
        tasks = {
            index + 1: [int(label.strip()) for label in group.split(",")]
            for index, group in enumerate(value.split(";"))
        }
        labels = [label for group in tasks.values() for label in group]
        if sorted(labels) != list(range(1, nclasses + 1)):
            raise ValueError()
    except (AttributeError, ValueError):
        parser.error("--tasks must contain every foreground class from 1 to {} exactly once, with nonempty groups.".format(nclasses))
    return tasks


def _validate(args, parser):
    if args.download and any(DATASETS[name]["runner"] != "standard" for name in args.download):
        parser.error("--download only supports standard datasets; supply local GeoTIFF files for Dizhi/Hunan.")
    if args.patch_size < 3 or args.patch_size % 2 != 1:
        parser.error("--patch_size must be odd and >= 3.")
    for name in ("epoch", "batch_size", "pretrain_epochs", "runs", "test_stride", "vit_dim", "vit_depth", "vit_mlp_dim", "vit_heads", "embedding_dim", "decoder_dim", "decoder_depth", "decoder_heads", "decoder_mlp_dim"):
        if getattr(args, name) < 1:
            parser.error("--{} must be positive.".format(name))
    if args.num_workers < 0 or args.memory_size_per_class < 0:
        parser.error("--num_workers and --memory_size_per_class cannot be negative.")
    if args.vit_dim % args.vit_heads:
        parser.error("--vit_dim must be divisible by --vit_heads.")
    if args.decoder_dim % args.decoder_heads:
        parser.error("--decoder_dim must be divisible by --decoder_heads.")
    if not math.isfinite(args.training_sample) or args.training_sample <= 0:
        parser.error("--training_sample must be finite and positive.")
    if not 0 < args.train_val_split <= 1:
        parser.error("--train_val_split must be in (0, 1].")
    if not 0 <= args.masking_ratio < 1:
        parser.error("--masking_ratio must be in [0, 1).")
    if args.runner != "dizhi":
        return
    if args.test_stride != 1:
        parser.error("Dizhi requires --test_stride 1 for complete valid-pixel inference.")
    if args.test_per_class < 1:
        parser.error("--test-per-class must be positive.")
    if args.class_balancing:
        parser.error("Dizhi uses balanced per-class sampling; class_balancing is unsupported.")
    if args.train_set or args.test_set or args.restore or args.download or args.with_exploration:
        parser.error("Dizhi uses its own split and paths; train_set/test_set/restore/download/with_exploration are unsupported.")
    if args.sampling_mode != "fixed" or args.training_sample != int(args.training_sample):
        parser.error("Dizhi requires fixed sampling and an integer --training_sample.")
    if args.model != "CLIP_Pro":
        parser.error("The Dizhi continual-learning runner supports CLIP_Pro.")
    if args.mixture_augmentation:
        parser.error("Dizhi mixture_augmentation is disabled because coordinates and labels would be shuffled separately.")
    for name in ("sar_bands", "figure_hsi_bands", "figure_sar_bands"):
        bands = getattr(args, name)
        if bands is not None and any(band < 1 for band in bands):
            parser.error("--{} uses positive, one-based band indices.".format(name.replace("_", "-")))


def parse_args(argv=None):
    """Return (namespace, parser), resolving defaults before the final parse."""
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--dataset", type=_dataset_name, default=DEFAULT_DATASET)
    selected, _ = selector.parse_known_args(argv)
    parser = build_parser(selected.dataset)
    args = parser.parse_args(argv)
    spec = get_dataset_config(args.dataset)
    args.runner = spec["runner"]
    args.nclasses = spec["nclasses"]
    args.task_definitions = _parse_tasks(args.tasks, args.nclasses, parser)
    task_count = len(args.task_definitions)
    if args.num_tasks is not None and args.num_tasks != task_count:
        parser.error("--num_tasks must match the {} groups in --tasks.".format(task_count))
    args.num_tasks = task_count
    args.tasks = tasks_to_string(args.task_definitions)
    _validate(args, parser)
    path_options = [
        "folder", "local_clip_path", "pretrained_encoder_fold", "output",
        "restore", "train_set", "test_set",
    ]
    if args.runner == "dizhi":
        path_options.extend(["hsi", "sar", "gt"])
    for name in path_options:
        value = getattr(args, name)
        if value is not None:
            # Defaults are project-relative absolute paths; user paths use launch cwd.
            setattr(args, name, str(Path(value).expanduser().resolve()))
    args.folder = os.path.join(args.folder, "")
    return args, parser

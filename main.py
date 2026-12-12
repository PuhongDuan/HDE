#!/usr/bin/env python3
"""Unified, dependency-light entry point for all supported datasets."""

import json

from experiments.cli import parse_args
from experiments.config import DATASETS, tasks_to_string


def main(argv=None):
    args, _ = parse_args(argv)
    if args.list_datasets:
        print("Dataset       Classes  Runner    Tasks")
        for name, spec in DATASETS.items():
            print("{:<13} {:>7}  {:<8}  {}".format(
                name, spec["nclasses"], spec["runner"], tasks_to_string(spec["tasks"])
            ))
        print("Alias: Hunan -> Dizhi6 (all dataset names are case-insensitive).")
        return 0
    if args.dry_run:
        print(json.dumps(vars(args), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.runner == "dizhi":
        from experiments.dizhi import run
    else:
        from experiments.standard import run
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

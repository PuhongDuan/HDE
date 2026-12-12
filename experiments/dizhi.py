"""GeoTIFF preparation and six/seven-class experiment runner."""
import json
from datetime import datetime
from pathlib import Path


def run(args):
    from dizhi_data import load_dizhi, split_labels, save_data_report
    from export_dizhi_figures import export_final_inputs

    args.output = str(Path(args.output) / args.dataset /
                      datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    bundle = load_dizhi(args.hsi, args.sar, args.gt, args.nclasses, args.sar_bands)
    _, _, gt, valid, meta, report = bundle
    _, _, counts = split_labels(gt, args.nclasses, int(args.training_sample),
                                args.test_per_class, args.seed, args.patch_size)
    report['split_counts'] = counts
    report['task_definitions'] = args.task_definitions
    save_data_report(args.output, valid, meta, report)
    export_final_inputs(args, bundle)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print('Output:', args.output)
    if args.check_data:
        return
    from dizhi_training import run as train
    train(args, bundle)

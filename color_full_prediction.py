"""Color a FULL prediction MAT. No GT, task IDs, or internal class masking."""
import argparse,json
from pathlib import Path
import numpy as np
import scipy.io as sio
from dizhi_data import read_tif,raw_hsi_mask,COLORS
from dizhi_export import save_transparent_prediction


def color_full_prediction(pred,valid):
    if pred.ndim!=2 or pred.shape!=valid.shape:
        raise ValueError('Prediction and original HSI must have identical H,W; do not use cropped PNG data')
    if not np.isfinite(pred).all() or np.any(pred!=np.floor(pred)) or pred.min()<0 or pred.max()>7:
        raise ValueError('Expected GT-style prediction IDs: 0 background, 1..7 classes; model indices 0..6 must first be mapped correctly')
    labels=pred.astype(np.uint8)
    rgb=COLORS[labels]
    rgb[~valid]=0
    return rgb,{'inside_class_counts':{str(c):int(np.count_nonzero(labels[valid]==c)) for c in range(8)},
                'inside_zero_pixels':int(np.count_nonzero(labels[valid]==0)),
                'inside_predictions_changed':0,'road_RGB':COLORS[7].tolist()}


def main(argv=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--hsi',required=True)
    p.add_argument('--prediction-mat',required=True)
    p.add_argument('--key',default='prediction_map')
    p.add_argument('--output',required=True)
    a=p.parse_args(argv)
    out=Path(a.output);audit_path=out.with_suffix('.audit.json')
    if out.suffix.lower()!='.png':p.error('Output must be PNG to preserve transparency')
    if out.exists() or audit_path.exists():raise FileExistsError('Use a new output name')
    hsi,meta=read_tif(a.hsi);valid=raw_hsi_mask(hsi,meta['nodata']);del hsi
    if not valid.any():raise ValueError('Empty HSI footprint')
    data=sio.loadmat(a.prediction_mat)
    if a.key not in data:raise ValueError('Available MAT keys: '+str([k for k in data if not k.startswith('__')]))
    rgb,report=color_full_prediction(data[a.key],valid)
    out.parent.mkdir(parents=True,exist_ok=True)
    report.update(save_transparent_prediction(out,rgb,valid))
    report.update(prediction_mat=a.prediction_mat,key=a.key,hsi=a.hsi,mode='full_prediction_only_no_GT_no_task_mask')
    audit_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    if report['inside_zero_pixels']:
        print('WARNING: %d valid HSI pixels already have label 0 in the source MAT. They remain opaque black; this script does not mask or infer internal labels.'%report['inside_zero_pixels'])
    print('Saved:',out);print(json.dumps(report,indent=2))
if __name__=='__main__':main()

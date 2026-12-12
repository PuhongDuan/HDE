# -*- coding: utf-8 -*-
"""Re-export an existing prediction MAT using RAW HSI; no training or SAR needed."""
import argparse
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
from dizhi_data import read_tif, raw_hsi_mask, COLORS, check_grid
from dizhi_export import masked_prediction, save_transparent_prediction

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--hsi',required=True)
    p.add_argument('--gt',required=True)
    p.add_argument('--seen-classes',required=True,nargs='+',type=int)
    p.add_argument('--prediction-mat',required=True)
    p.add_argument('--key',default='prediction_map')
    p.add_argument('--output',required=True,help='A new output PNG path')
    a=p.parse_args()
    output=Path(a.output)
    if output.suffix.lower() != '.png':p.error('--output must end in .png')
    mat_output=output.with_suffix('.mat')
    report_output=output.with_suffix('.audit.json')
    for f in (output,mat_output,report_output):
        if f.exists():raise FileExistsError('Use a new output name: %s'%f)
    hsi,meta=read_tif(a.hsi)
    valid=raw_hsi_mask(hsi,meta['nodata'])
    del hsi
    pred=sio.loadmat(a.prediction_mat)[a.key]
    if not np.isfinite(pred).all() or np.any(pred!=np.floor(pred)) or pred.min()<0 or pred.max()>7:
        raise ValueError('Prediction MAT must contain integer class IDs 0..7')
    clean,valid,audit=masked_prediction(pred,valid)
    gt,gm=read_tif(a.gt);check_grid(meta,gm)
    if gt.shape!=valid.shape+(1,):raise ValueError('GT shape mismatch')
    clean[~np.isin(gt[...,0],a.seen_classes)]=0
    clean=clean.astype(np.uint8)
    output.parent.mkdir(parents=True,exist_ok=True)
    audit.update(save_transparent_prediction(output,COLORS[clean],valid))
    sio.savemat(mat_output,{'prediction_map':clean})
    report_output.write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
    print('Saved:',output,mat_output,report_output)

if __name__=='__main__':main()

# -*- coding: utf-8 -*-
"""Re-export an existing prediction MAT using RAW HSI; no training or SAR needed."""
import argparse
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
from dizhi_data import read_tif, raw_hsi_mask, COLORS
from dizhi_export import masked_prediction, save_transparent_prediction

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--hsi',required=True)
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
    data=sio.loadmat(a.prediction_mat)
    if a.key not in data:
        raise ValueError('MAT key %r missing. Available keys: %s'%(a.key,[k for k in data if not k.startswith('__')]))
    pred=data[a.key]
    if not np.isfinite(pred).all() or np.any(pred!=np.floor(pred)) or pred.min()<0 or pred.max()>7:
        raise ValueError('Prediction MAT must contain integer class IDs 0..7')
    clean,valid,audit=masked_prediction(pred,valid)
    audit.update(mode='full_map_HSI_mask_only',road_RGB=COLORS[7].tolist(),inside_predictions_preserved=True)
    clean=clean.astype(np.uint8)
    output.parent.mkdir(parents=True,exist_ok=True)
    audit.update(save_transparent_prediction(output,COLORS[clean],valid))
    sio.savemat(mat_output,{'prediction_map':clean})
    report_output.write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
    print('Saved:',output,mat_output,report_output)

if __name__=='__main__':main()

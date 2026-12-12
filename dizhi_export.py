"""Enforce the raw HSI footprint at export, independently of model predictions."""
import numpy as np
from PIL import Image

def masked_prediction(prediction, valid_mask):
    if valid_mask is None:
        raise ValueError('Dizhi export requires the RAW HSI validity mask')
    valid = np.asarray(valid_mask, dtype=bool)
    pred = np.asarray(prediction)
    if valid.shape != pred.shape or pred.ndim != 2:
        raise ValueError('Prediction and RAW HSI mask must be the same 2D shape')
    outside = pred[~valid]
    labels, counts = np.unique(outside, return_counts=True)
    audit = {'invalid_pixels': int((~valid).sum()),
             'outside_nonzero_before_export': int(np.count_nonzero(outside)),
             'outside_classes_before_export': {str(int(k)):int(v) for k,v in zip(labels,counts)}}
    clean = pred.copy()
    clean[~valid] = 0
    return clean, valid, audit

def save_transparent_prediction(path, rgb, valid):
    rgb = np.asarray(rgb, dtype=np.uint8).copy()
    if rgb.shape != valid.shape + (3,):
        raise ValueError('RGB image and mask shapes disagree')
    rgb[~valid] = 0
    rgba = np.dstack([rgb, np.where(valid,255,0).astype(np.uint8)])
    Image.fromarray(rgba, mode='RGBA').save(path)
    # Verify the actual file, not just the array passed to the writer.
    with Image.open(path) as im:
        if im.mode != 'RGBA':
            raise RuntimeError('Saved prediction PNG lost its alpha channel')
        alpha = np.asarray(im.getchannel('A'))
        if np.any(alpha[~valid] != 0) or np.any(alpha[valid] != 255):
            raise RuntimeError('Saved PNG transparency does not match the RAW HSI mask')
    return {'png_mode':'RGBA', 'transparent_pixels':int((~valid).sum()),
            'opaque_pixels':int(valid.sum()), 'outside_nonzero_after_export':0}

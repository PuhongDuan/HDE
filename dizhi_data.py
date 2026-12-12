# -*- coding: utf-8 -*-
"""Dizhi GeoTIFF IO. No torch import: data checks can run before training."""
import json
from pathlib import Path
import numpy as np
import tifffile

NAMES = ['Background', 'Farmland', 'Forest', 'Residential', 'Industrial', 'Water', 'Bare soil', 'Road']
COLORS = np.array([[0,0,0], [255,215,0], [34,139,34], [255,80,80],
                   [180,70,210], [30,120,255], [190,140,85], [0,255,255]], dtype=np.uint8)

def read_tif(path):
    with tifffile.TiffFile(path) as f:
        s = f.series[0]
        a = s.asarray()
        axes = s.axes
        geo = f.geotiff_metadata or {}
        nd = f.pages[0].tags.get(42113)
        nodata = float(nd.value.rstrip('\x00')) if nd else None
        tags = []
        for code in (33550, 33922, 34264, 34735, 34736, 34737):
            t = f.pages[0].tags.get(code)
            if t:
                tags.append((code, int(t.dtype), t.count, t.value, False))
    if a.ndim == 2 and axes == 'YX':
        a = a[..., None]
    elif a.ndim == 3 and 'Y' in axes and 'X' in axes:
        band = next(i for i, ax in enumerate(axes) if ax not in 'YX')
        a = np.moveaxis(a, (axes.index('Y'), axes.index('X'), band), (0,1,2))
    else:
        raise ValueError('Unsupported TIFF axes %s: %s' % (axes, path))
    return a, {'geo': geo, 'nodata': nodata, 'tags': tags, 'path': str(path)}

def check_grid(reference, other):
    a, b = reference['geo'], other['geo']
    for k in ('ProjectedCSTypeGeoKey', 'GeographicTypeGeoKey', 'GTRasterTypeGeoKey',
              'ModelPixelScale', 'ModelTiepoint', 'ModelTransformation'):
        if k in a or k in b:
            if k not in a or k not in b or not np.allclose(a[k], b[k], rtol=0, atol=1e-7):
                raise ValueError('Raster grid mismatch (%s): %s' % (k, other['path']))
    if not a or not b:
        raise ValueError('GeoTIFF georeferencing required; equal array sizes do not prove alignment.')

def raw_hsi_mask(hsi, nodata=None):
    valid = np.all(np.isfinite(hsi), axis=-1) & np.any(hsi != 0, axis=-1)
    if nodata is not None and np.isfinite(nodata):
        valid &= ~np.any(hsi == nodata, axis=-1) if nodata != 0 else np.any(hsi != 0, axis=-1)
    return valid

def normalize_bands(a, mask):
    out = np.zeros(a.shape, dtype=np.float32)
    stats = []
    for k in range(a.shape[-1]):
        v = a[..., k][mask]
        if not np.isfinite(v).all():
            raise ValueError('Non-finite input inside the HSI footprint, band %d' % (k+1))
        lo, hi = float(v.min()), float(v.max())
        if hi > lo:
            out[..., k][mask] = (v.astype(np.float32) - lo) / (hi - lo)
        stats.append([lo, hi])
    return out, stats

def load_dizhi(hsi_path, sar_path, gt_path, nclasses, sar_bands=None):
    hsi, meta = read_tif(hsi_path)
    valid = raw_hsi_mask(hsi, meta['nodata'])
    if not valid.any():
        raise ValueError('HSI has no valid pixels')
    sar, sar_meta = read_tif(sar_path)
    gt3, gt_meta = read_tif(gt_path)
    check_grid(meta, sar_meta)
    check_grid(meta, gt_meta)
    if hsi.shape[:2] != sar.shape[:2] or gt3.shape != hsi.shape[:2] + (1,):
        raise ValueError('HSI, SAR and single-band GT must share exactly the same grid')
    gt = gt3[..., 0]
    if not np.isfinite(gt).all() or np.any(gt != np.floor(gt)) or gt.min() < 0 or gt.max() > nclasses:
        raise ValueError('GT values must be integers 0..%d; do not silently remap labels' % nclasses)
    if sar_bands is not None:
        if not sar_bands or min(sar_bands) < 1 or max(sar_bands) > sar.shape[-1]:
            raise ValueError('--sar-bands uses one-based existing band numbers')
        sar = sar[..., [b-1 for b in sar_bands]]
    nd = sar_meta['nodata']
    if nd is not None and np.isfinite(nd) and np.any(sar[valid] == nd):
        raise ValueError('SAR nodata inside HSI footprint: repair registration/coverage before training')
    original_counts = np.bincount(gt.ravel().astype(np.int64), minlength=nclasses+1)
    excluded = np.bincount(gt[~valid].astype(np.int64), minlength=nclasses+1)
    gt = gt.astype(np.uint8, copy=True)
    gt[~valid] = 0  # Effective training labels only; never edit the source GT.
    img1, hs = normalize_bands(hsi, valid)
    del hsi
    img2, ss = normalize_bands(sar, valid)
    report = {'shape': list(gt.shape), 'bands': [img1.shape[-1], img2.shape[-1]],
              'classes': NAMES[:nclasses+1], 'original_counts': original_counts.tolist(),
              'valid_hsi_pixels': int(valid.sum()), 'invalid_hsi_pixels': int((~valid).sum()),
              'excluded_label_counts': excluded.tolist(), 'hsi_minmax': hs, 'sar_minmax': ss,
              'hsi': str(hsi_path), 'sar': str(sar_path), 'gt': str(gt_path), 'sar_bands': sar_bands}
    return img1, img2, gt, valid, meta, report

def split_labels(gt, nclasses, train_per_class=100, test_per_class=2000, seed=2, patch_size=3):
    if train_per_class < 1 or test_per_class < 1:
        raise ValueError('Per-class sample counts must be positive')
    eligible = gt.copy()
    # Match existing MultiModalX's strict x > p, y > p conditions.
    p = patch_size // 2
    eligible[:p+1] = 0
    eligible[:, :p+1] = 0
    eligible[-p:] = 0
    eligible[:, -p:] = 0
    rng = np.random.default_rng(seed)
    train, test = np.zeros_like(gt), np.zeros_like(gt)
    counts = {}
    for c in range(1, nclasses+1):
        ids = np.flatnonzero(eligible == c)
        if len(ids) < 2:
            raise ValueError('Class %d needs at least two eligible labelled pixels' % c)
        rng.shuffle(ids)
        nt = min(train_per_class, max(1, len(ids)//2))
        nv = min(test_per_class, len(ids)-nt)
        train.ravel()[ids[:nt]] = c
        test.ravel()[ids[nt:nt+nv]] = c
        counts[c] = {'available': len(ids), 'train': nt, 'test': nv}
    return train, test, counts

def valid_windows(img1_padded, img2_padded, valid, patch_size):
    """Each valid centre appears exactly once; invalid centres are never yielded."""
    for r in range(valid.shape[0]):
        for c in np.flatnonzero(valid[r]):
            yield (img1_padded[r:r+patch_size, c:c+patch_size],
                   img2_padded[r:r+patch_size, c:c+patch_size], r, c, patch_size, patch_size)

def save_geotiff(path, array, meta):
    tifffile.imwrite(path, array.astype(np.uint8), photometric='minisblack',
                     compression='deflate', metadata=None,
                     extratags=meta['tags'] + [(42113, 's', 2, '0', False)])

def save_data_report(folder, valid, meta, report):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_geotiff(folder / 'hsi_valid_mask.tif', valid, meta)
    (folder / 'data_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


def stage_visibility(valid_mask, gt, seen_classes, is_final_task):
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.shape != gt.shape:
        raise ValueError('Stage GT and HSI mask shapes disagree')
    if is_final_task:
        return valid.copy()
    return valid & np.isin(gt, list(seen_classes))

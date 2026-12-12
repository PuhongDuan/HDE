"""Export aligned HSI/SAR/GT RGBA figures; no torch or training required."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from dizhi_data import read_tif,raw_hsi_mask,check_grid,COLORS


def stretch(channel,valid,percentiles):
    values=channel[valid]
    if not np.isfinite(values).all():raise ValueError('Nonfinite data within HSI footprint')
    lo,hi=np.percentile(values,percentiles)
    out=np.zeros(channel.shape,dtype=np.uint8)
    if hi>lo:out[valid]=np.rint(np.clip((values.astype(np.float64)-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    return out,[float(lo),float(hi)]


def write_rgba(path,rgb,valid):
    rows=np.flatnonzero(valid.any(axis=1));cols=np.flatnonzero(valid.any(axis=0))
    if not len(rows):raise ValueError('Empty footprint')
    r0,r1=int(rows[0]),int(rows[-1])+1;c0,c1=int(cols[0]),int(cols[-1])+1
    valid=valid[r0:r1,c0:c1];rgb=rgb[r0:r1,c0:c1]
    a=np.zeros(valid.shape+(4,),dtype=np.uint8)
    a[valid,:3]=rgb[valid];a[valid,3]=255
    Image.fromarray(a,'RGBA').save(path)
    # Full-resolution scientific output + lightweight lossless RGBA preview.
    preview=Image.fromarray(a,'RGBA')
    resampling=getattr(Image,'Resampling',Image)
    preview.thumbnail((1600,1600),resampling.NEAREST)
    path=Path(path)
    preview.save(path.with_name(path.stem+'_preview.png'))
    with Image.open(path) as im:
        restored=np.asarray(im)
        if im.mode!='RGBA' or not np.array_equal(restored[...,3],valid.astype(np.uint8)*255):
            raise AssertionError('Export alpha verification failed')
    return {'crop_rc_exclusive':[r0,r1,c0,c1],'size':[int(valid.shape[1]),int(valid.shape[0])],
            'transparent_pixels':int((~valid).sum()),'opaque_pixels':int(valid.sum())}


def main(argv=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--hsi',required=True);p.add_argument('--sar',required=True)
    p.add_argument('--gt',required=True,nargs='+')
    p.add_argument('--hsi-bands',type=int,nargs=3,default=[16,8,3],help='One-based RGB bands; not wavelength labels')
    p.add_argument('--sar-bands',type=int,nargs=2,default=[1,2],help='One-based VV,VH channels')
    p.add_argument('--sar-units',choices=['db','linear'],required=True)
    p.add_argument('--percentiles',type=float,nargs=2,default=[2,98])
    p.add_argument('--gt-background',type=int,nargs=3,default=[0,0,0],help='Display color for GT=0 within footprint')
    p.add_argument('--output',default='figures_dizhi')
    a=p.parse_args(argv)
    if not 0<=a.percentiles[0]<a.percentiles[1]<=100:p.error('Invalid percentiles')
    if min(a.gt_background)<0 or max(a.gt_background)>255:p.error('Invalid background color')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    hsi,meta=read_tif(a.hsi);valid=raw_hsi_mask(hsi,meta['nodata'])
    if not valid.any():raise ValueError('No valid HSI pixels')
    if min(a.hsi_bands)<1 or max(a.hsi_bands)>hsi.shape[2]:raise ValueError('Invalid HSI bands')
    rgb=np.zeros(valid.shape+(3,),dtype=np.uint8);stats=[]
    for i,b in enumerate(a.hsi_bands):rgb[...,i],st=stretch(hsi[...,b-1],valid,a.percentiles);stats.append(st)
    report={'hsi':{'path':a.hsi,'RGB_bands_1based':a.hsi_bands,'stretch_limits':stats},'percentiles':a.percentiles}
    report['mask']=write_rgba(out/'HSI_false_color.png',rgb,valid)
    del hsi,rgb
    sar,sm=read_tif(a.sar);check_grid(meta,sm)
    if sar.shape[:2]!=valid.shape:raise ValueError('SAR shape mismatch')
    if min(a.sar_bands)<1 or max(a.sar_bands)>sar.shape[2]:raise ValueError('Invalid SAR bands')
    selected=sar[...,[b-1 for b in a.sar_bands]].astype(np.float32)
    if sm['nodata'] is not None and np.any(selected[valid]==sm['nodata']):raise ValueError('SAR nodata inside HSI footprint')
    if not np.isfinite(selected[valid]).all():raise ValueError('SAR nonfinite inside HSI footprint')
    if a.sar_units=='linear':
        if np.any(selected[valid]<=0):raise ValueError('Linear SAR backscatter must be positive inside footprint')
        for i in range(2):selected[...,i][valid]=10*np.log10(selected[...,i][valid])
    channels=[selected[...,0],selected[...,1],selected[...,0]-selected[...,1]]
    rgb=np.zeros(valid.shape+(3,),dtype=np.uint8);stats=[]
    for i,ch in enumerate(channels):rgb[...,i],st=stretch(ch,valid,a.percentiles);stats.append(st)
    write_rgba(out/'SAR_VV_VH_difference.png',rgb,valid)
    report['sar']={'path':a.sar,'input_units':a.sar_units,'bands_1based':a.sar_bands,
                   'RGB':['VV_dB','VH_dB','VV_dB - VH_dB'],'stretch_limits':stats,'angle_used':False}
    del sar,selected,channels,rgb
    report['gt']=[]
    for index,path in enumerate(a.gt,1):
        gt,gm=read_tif(path);check_grid(meta,gm)
        if gt.shape!=valid.shape+(1,):raise ValueError('GT must be single band and aligned')
        gt=gt[...,0]
        if not np.isfinite(gt).all() or np.any(gt!=np.floor(gt)) or gt.min()<0 or gt.max()>7:
            raise ValueError('GT must contain integer class IDs from 0 to 7.')
        palette=COLORS.copy();palette[0]=a.gt_background
        rgb=palette[gt.astype(np.uint8)]
        name='GT.png' if len(a.gt)==1 else 'GT_%d_%s.png'%(index,Path(path).stem)
        write_rgba(out/name,rgb,valid)
        report['gt'].append({'source':path,'output':name,'inside_background_RGB':a.gt_background,'palette_RGB':palette.tolist()})
    (out/'figure_settings.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',out.resolve());print(report['mask'])

def export_final_inputs(args,bundle=None):
    main(['--hsi',args.hsi,'--sar',args.sar,'--gt',args.gt,
                 '--sar-units',args.figure_sar_units,
                 '--hsi-bands',*map(str,args.figure_hsi_bands),
                 '--sar-bands',*map(str,args.figure_sar_bands),
                 '--output',str(Path(args.output)/'input_visualizations')])
    if bundle is None:
        hsi,meta=read_tif(args.hsi);valid=raw_hsi_mask(hsi,meta['nodata']);del hsi
        gt,_=read_tif(args.gt);gt=gt[...,0]
    else:
        gt,valid=bundle[2],bundle[3]
    seen=[]
    for task_id,classes in sorted(args.task_definitions.items()):
        seen.extend(classes)
        export_task_gt(Path(args.output)/'input_visualizations'/('GT_task%d.png'%task_id),gt,valid,seen)


def export_task_gt(path,gt,valid,seen_classes):
    # Unseen labels inside the footprint are opaque black, NOT transparent.
    stage=np.where(np.isin(gt,list(seen_classes)),gt,0).astype(np.uint8)
    write_rgba(path,COLORS[stage],valid)


if __name__=='__main__':main()

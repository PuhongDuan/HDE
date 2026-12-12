"""Current-model complexity reporting and offline checkpoint profiling."""
import json
from pathlib import Path


def readable(value):
    if value is None:return 'not measured'
    for unit,scale in [('T',1e12),('G',1e9),('M',1e6),('K',1e3)]:
        if abs(value)>=scale:return '%.3f%s'%(value/scale,unit)
    return '%.3f'%value


def measure(model,bands,window,inference_time=None):
    import copy,torch
    params=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    flops=None;error=None
    try:
        replica=copy.deepcopy(model).cpu().eval()
        for module in replica.modules():
            if hasattr(module,'fused_attn'):module.fused_attn=False
        h=torch.zeros(1,int(bands[0]),int(window),int(window))
        s=torch.zeros(1,int(bands[1]),int(window),int(window))
        with torch.no_grad():
            replica(h,s)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                replica(h,s)
        flops=int(sum(e.flops or 0 for e in prof.key_averages()))
        if flops<=0:raise RuntimeError('No supported FLOPs measured')
    except Exception as exc:
        flops=None;error=str(exc)
    return dict(FLOPs=readable(flops),Params=readable(params),FLOPs_raw=flops,Params_raw=params,
                Trainable_Params=readable(trainable),Trainable_Params_raw=trainable,
                inference_time=inference_time,
                inference_time_readable=None if inference_time is None else '%.3f s (%.2f min)'%(inference_time,inference_time/60),
                adapter_count=len(model.adapters),classifier_count=len(model.classifier_weights),
                input_shape=[[1,int(bands[0]),int(window),int(window)],[1,int(bands[1]),int(window),int(window)]],
                FLOPs_scope='Per-window model forward, all current adapters; supported-op estimate, multiply+add=2 FLOPs. Excludes external expert-forest routing/prototype scoring and unsupported operations; not full-image FLOPs.',
                profiling_error=error)


def main():
    import argparse,torch
    from model.CLIP_Pro import MultiModalCLIP
    p=argparse.ArgumentParser(__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--inference-time',type=float);a=p.parse_args()
    # This checkpoint contains an expert_forest object; deserialization requires a trusted checkpoint.
    try:c=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    except TypeError:c=torch.load(a.checkpoint,map_location='cpu')
    arch=c['architecture'];state=c['model_state_dict']
    count=max(int(k.split('.')[1]) for k in state if k.startswith('adapters.'))+1
    model=MultiModalCLIP(num_tasks=count,image_size=arch['patch_size'],hsi_channels=arch['n_bands'][0],
                        lidar_channels=arch['n_bands'][1],vit_dim=arch['vit_dim'],vit_depth=arch['vit_depth'],
                        vit_heads=arch['vit_heads'],mlp_dim=arch['vit_mlp_dim'],final_embedding_dim=arch['embedding_dim'])
    model.ensure_classifiers([int(k.split('.')[1]) for k in state if k.startswith('classifier_weights.')])
    model.load_state_dict(state,strict=True)
    result=measure(model,arch['n_bands'],arch['patch_size'],a.inference_time)
    result.pop('Trainable_Params');result.pop('Trainable_Params_raw') # requires_grad is not saved in state_dict.
    path=Path(a.checkpoint).parent/'model_complexity.json'
    path.write_text(json.dumps({'Model_Complexity':result},indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Saved:',path)
if __name__=='__main__':main()

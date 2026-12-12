"""Regression tests without GPU/torch. The inference function executes with a
NumPy tensor test double; this verifies mask/control flow, not model accuracy.
"""
import ast
import itertools
import tempfile
import types
import unittest
from pathlib import Path
import numpy as np
from dizhi_data import (raw_hsi_mask, normalize_bands, split_labels, valid_windows,
                        check_grid, read_tif, save_geotiff, COLORS)
from experiments.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]

class Tensor(np.ndarray):
    def __new__(cls, value): return np.asarray(value).view(cls)
    def to(self, *a, **k): return self
    def float(self): return Tensor(self.astype(np.float32))
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
    def unsqueeze(self, dim): return Tensor(np.expand_dims(self, dim))
    def squeeze(self, dim=None): return Tensor(np.squeeze(np.asarray(self), axis=dim))
    def t(self): return self.T
    def exp(self): return Tensor(np.exp(self))

def extract_function(name, env):
    tree = ast.parse((ROOT/'model_utils.py').read_text(encoding='utf-8'))
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    fn.decorator_list = []
    module = ast.Module(body=[fn], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(ROOT/'model_utils.py'), 'exec'), env)
    return env[name]

def fake_environment():
    torch = types.SimpleNamespace(
        Tensor=Tensor, long=np.int64, zeros=lambda shape, **k: Tensor(np.zeros(shape)),
        ones=lambda *shape, **k: Tensor(np.ones(shape)),
        full=lambda shape, v, **k: Tensor(np.full(shape,v)),
        stack=lambda a, dim=0: Tensor(np.stack(a,axis=dim)),
        cat=lambda a, dim=0: Tensor(np.concatenate(a,axis=dim)),
        from_numpy=Tensor, matmul=lambda a,b:Tensor(a@b), bmm=lambda a,b:Tensor(a@b),
        sum=lambda a,dim=0:Tensor(np.sum(a,axis=dim)),
        max=lambda a,dim=0:(Tensor(np.max(a,axis=dim)),Tensor(np.argmax(a,axis=dim))))
    F = types.SimpleNamespace(
        normalize=lambda a,p=2,dim=-1:Tensor(a/np.maximum(np.linalg.norm(a,axis=dim,keepdims=True),1e-12)),
        softmax=lambda a,dim:Tensor(np.exp(a-np.max(a,axis=dim,keepdims=True))/np.exp(a-np.max(a,axis=dim,keepdims=True)).sum(axis=dim,keepdims=True)))
    def group(n, iterable):
        iterator=iter(iterable)
        while True:
            batch=tuple(itertools.islice(iterator,n))
            if not batch: return
            yield batch
    env={'np':np,'torch':torch,'F':F,'tqdm':lambda x,**k:x,'grouper':group}
    env['mirror_padding']=extract_function('mirror_padding',env)
    return env

class MaskTests(unittest.TestCase):
    def test_raw_mask_and_normalized_zero(self):
        a=np.array([[[0,0],[2,3],[4,6]], [[np.nan,2],[0,3],[4,6]]],dtype=float)
        mask=raw_hsi_mask(a)
        self.assertEqual(mask.tolist(),[[False,True,True],[False,True,True]])
        out,_=normalize_bands(a,mask)
        self.assertTrue(np.all(out[~mask]==0))
        self.assertEqual(out[1,1].tolist(),[0,0])
        self.assertTrue(mask[1,1])  # Never reconstruct the footprint after normalization.

    def test_rare_classes_and_no_overlap(self):
        gt=np.zeros((30,30),dtype=np.uint8)
        for c in range(1,8): gt[3*c:3*c+2,3:20]=c
        gt[gt==7]=0
        gt[24,5:7]=7
        train,test,counts=split_labels(gt,7,100,2000)
        self.assertEqual(counts[7]['train'],1)
        self.assertEqual(counts[7]['test'],1)
        self.assertFalse(np.any((train>0)&(test>0)))
        np.testing.assert_array_equal(train,split_labels(gt,7,100,2000)[0])

    def test_masked_inference_both_routes(self):
        for expert in (False,True):
            env=fake_environment()
            infer=extract_function('test_full_image',env)
            class Model:
                logit_scale=Tensor(0.)
                seen=0
                def to(self,*a): return self
                def eval(self): return self
                def __call__(self,hsi,sar):
                    self.seen+=len(hsi)
                    features=Tensor(np.tile([0.,1.],(len(hsi),1)))
                    return features,[features]
            class Forest:
                def route_weights_over_adapters(self,f,classes,n): return Tensor(np.ones((len(f),1)))
                def path_adapter_weights_for_class(self,f,c): return [0],Tensor(np.ones((len(f),1)))
            mask=np.array([[True,False,True],[False,True,True],[True,True,False]])
            hsi=np.zeros((3,3,2),dtype=np.float32)  # Valid centres may normalize to zero.
            sar=np.ones((3,3,3),dtype=np.float32)*10  # SAR covers invalid HSI exterior.
            hp={'hsi_valid_mask':mask,'device':'cpu','patch_size':3,'batch_size':2,
                'test_stride':1,'task_definitions':{1:[2,5]}}
            if expert: hp['expert_forest']=Forest()
            model=Model()
            pred=infer(model,hsi,sar,hp,Tensor([[1.,0.],[0.,1.]]),[2,5],
                       {2:Tensor([1.,0.]),5:Tensor([0.,1.])},1)
            self.assertEqual(model.seen,int(mask.sum()))
            self.assertTrue(np.all(pred[mask]==5))
            self.assertTrue(np.all(pred[~mask]==0))
            self.assertTrue(np.all(COLORS[pred][~mask]==0))
            hp.pop('hsi_valid_mask')
            hp['dataset']='Dizhi7'
            with self.assertRaises(ValueError):
                infer(model,hsi,sar,hp,Tensor([[1.,0.],[0.,1.]]),[2,5],
                      {2:Tensor([1.,0.]),5:Tensor([0.,1.])},1)

    def test_geotiff_roundtrip_and_grid_rejection(self):
        meta={'tags':[(33550,'d',3,(14.,14.,0.),False),
                      (33922,'d',6,(0.,0.,0.,717752.,3086482.,0.),False),
                      (34735,'H',12,(1,1,0,2,1024,0,1,1,3072,0,1,32649),False)]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'mask.tif'
            save_geotiff(path,np.array([[0,1],[1,0]]),meta)
            a,m=read_tif(path)
            self.assertEqual(a.shape,(2,2,1))
            self.assertEqual(m['geo']['ProjectedCSTypeGeoKey'],32649)
            check_grid(m,m)
            other=dict(m,geo=dict(m['geo'],ModelPixelScale=[15.,14.,0.]))
            with self.assertRaises(ValueError): check_grid(m,other)

    def test_parser_variants(self):
        for n in (6,7):
            a=build_parser('Dizhi%d'%n).parse_args(['--hsi','a','--sar','b'])
            self.assertEqual(a.dataset,'Dizhi%d'%n)
            self.assertFalse(a.do_pretrain)
            self.assertIn('Dizhi%d'%n,a.gt)
            self.assertEqual(a.num_workers,0)

    def test_gt_path_does_not_collide_with_dataset_argument(self):
        tree = ast.parse((ROOT/'dizhi_training.py').read_text(encoding='utf-8'))
        run = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'run')
        start = next(i for i,x in enumerate(run.body) if isinstance(x, ast.Assign)
                     and isinstance(x.targets[0], ast.Name) and x.targets[0].id == 'hyperparams')
        for n in (6,7):
            args = build_parser('Dizhi%d'%n).parse_args(['--hsi','hsi.tif','--sar','sar.tif'])
            original = vars(args).copy()
            env = {'args':args}
            module = ast.Module(body=run.body[start:start+2], type_ignores=[])
            exec(compile(ast.fix_missing_locations(module), '<hyperparams>', 'exec'), env)
            def dataset_signature(data, data2, gt, is_replay=False, **hyperparams):
                return gt
            labels = np.ones((3,3), dtype=np.uint8)
            self.assertIs(dataset_signature(None, None, labels, **env['hyperparams']), labels)
            self.assertEqual(vars(args), original)
            self.assertNotIn('gt', env['hyperparams'])

if __name__=='__main__': unittest.main()

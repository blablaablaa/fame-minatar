import dataclasses,io,json,math,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scipy.special import ndtr
from fame_server.scaling import ScaleConfig,make_scaler,AccumulatorScale
from fame_server.value_learning import ValueConfig,build_fast,gaussian_targets,hl_gauss_loss,model_spec,model_from_bundle
from fame_server.models import CNN
from fame_server.monitor import Monitor
from fame_server.trainer import run_fame_td
from fame_server.io_utils import json_write,working_dir,torch_write
from fame_server.evaluation import load_checkpoint

class AccumulatorTests(unittest.TestCase):
    def test_forward_moments_and_readiness_without_completed_return_threshold(self):
        cfg=ScaleConfig(estimator='forward_accumulator',min_rewards=4,min_returns=999,smoothing=1)
        s=make_scaler(.5,cfg);s.start_task(0)
        for r,d in [(1,False),(0,True),(2,False),(0,True)]:s.observe(r,d)
        a=np.array([1,.5,2,1]);self.assertTrue(s.ready)
        self.assertAlmostEqual(s.a.var,a.var());self.assertAlmostEqual(s.raw_scale,np.sqrt(a.var()+cfg.variance_epsilon))
        self.assertAlmostEqual(s.effective(),s.raw_scale);self.assertEqual(s.accumulator,0)
    def test_resets_floor_and_max_guard(self):
        s=make_scaler(.99,ScaleConfig(estimator='forward_accumulator',min_rewards=1,smoothing=1,accumulator_bound=2))
        s.start_task(0);s.observe(10,False)
        self.assertAlmostEqual(s.effective(),5);s.reset_trace();self.assertEqual(s.accumulator,0)
        self.assertEqual(s.accumulator_max_abs,10)
        s.start_task(1);self.assertEqual(s.a.n,0);self.assertEqual(s.accumulator_max_abs,0)
        s.observe(0,True);self.assertAlmostEqual(s.effective(),.1)
        self.assertEqual(0/s.effective(),0)
    def test_checkpoint_has_accumulator_state(self):
        s=make_scaler(.9,ScaleConfig(estimator='forward_accumulator'));s.start_task(0);s.observe(1,False)
        x=s.state_dict();self.assertEqual(x['a']['n'],1);self.assertEqual(x['accumulator'],1)
        self.assertEqual(x['config']['estimator'],'forward_accumulator')

class HLGaussTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_integrated_gaussian_matches_scipy(self):
        edges=torch.linspace(-10.1,10.1,102,dtype=torch.float64)
        y=torch.tensor([-2.,0.,.3,1.2,4.],dtype=torch.float64);sigma=.15
        p=gaussian_targets(y,edges,sigma).numpy()
        ref=np.diff(ndtr((edges.numpy()[None,:]-y.numpy()[:,None])/sigma),axis=1)
        ref/=ref.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(p,ref,atol=1e-13,rtol=1e-10)
    def test_zero_target_and_extremes(self):
        c=ValueConfig(loss='hl_gauss');m=build_fast(7,6,c)
        y=torch.tensor([-1e8,-120.,0.,120.,1e8])
        p=gaussian_targets(y,m.edges,c.sigma)
        self.assertTrue(torch.isfinite(p).all());self.assertTrue((p>=0).all())
        torch.testing.assert_close(p.sum(1),torch.ones(5));self.assertLess(abs(float(p[2]@m.centers)),1e-5)
        self.assertEqual(int(p[0].argmax()),0);self.assertEqual(int(p[-1].argmax()),c.num_bins-1)
    def test_affine_target_encoding_invariance(self):
        e=torch.linspace(-10.1,10.1,102,dtype=torch.float64);y=torch.tensor([-2.,0.,3.],dtype=torch.float64)
        p=gaussian_targets(y,e,.15);q=gaussian_targets(3*y+7,3*e+7,.45)
        torch.testing.assert_close(p,q,atol=1e-12,rtol=1e-10)
    def test_cross_entropy_gradient_and_detached_labels(self):
        c=ValueConfig(loss='hl_gauss');m=build_fast(7,6,c)
        logits=torch.randn(4,c.num_bins,requires_grad=True);y=torch.tensor([0.,.2,1.,5.],requires_grad=True)
        loss,labels=hl_gauss_loss(logits,y,m);loss.backward()
        torch.testing.assert_close(logits.grad,(logits.detach().softmax(-1)-labels)/4)
        self.assertIsNone(y.grad);self.assertFalse(labels.requires_grad)
    def test_action_values_and_target_network_detachment(self):
        torch.manual_seed(3);c=ValueConfig(loss='hl_gauss');fast=build_fast(7,6,c);target=build_fast(7,6,c)
        states=torch.randn(8,7,10,10);actions=torch.arange(8)%6
        with torch.no_grad():y=torch.ones(8,1)+.99*target(states).max(1).values[:,None]
        logits=fast.logits(states);self.assertEqual(tuple(logits.shape),(8,6,c.num_bins))
        torch.testing.assert_close(fast(states),(logits.softmax(-1)*fast.centers).sum(-1))
        loss,_=hl_gauss_loss(logits[torch.arange(8),actions],y,fast);loss.backward()
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        self.assertGreater(float(fast.output.weight.grad.norm()),0)
        self.assertEqual(tuple(fast(states).shape),(8,6))
    def test_bc_uses_action_probabilities_and_freezes_meta(self):
        from torch.nn import functional as F
        torch.manual_seed(7);fast=build_fast(7,6,ValueConfig(loss='hl_gauss'));meta=CNN(7,6)
        x=torch.randn(8,7,10,10)
        with torch.no_grad():teacher=meta(x).softmax(-1)
        student=fast(x).log_softmax(-1)
        self.assertEqual(tuple(student.shape),(8,6))
        loss=F.kl_div(student,teacher,reduction='batchmean');loss.backward()
        self.assertTrue(all(p.grad is None for p in meta.parameters()))
        self.assertGreater(float(fast.output.weight.grad.norm()),0)
    def test_checkpoint_roundtrip_for_both_model_types(self):
        torch.manual_seed(4);cfg=ValueConfig(loss='hl_gauss');fast=build_fast(7,6,cfg);meta=CNN(7,6)
        x=torch.randn(3,7,10,10)
        b=dict(in_channels=7,num_actions=6,fast=fast.state_dict(),meta=meta.state_dict(),
               model_specs=dict(fast=model_spec(fast),meta=model_spec(meta)))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'model.pt';torch_write(p,b);loaded=load_checkpoint(p)
            torch.testing.assert_close(model_from_bundle(loaded,'fast','cpu')(x),fast(x))
            torch.testing.assert_close(model_from_bundle(loaded,'meta','cpu')(x),meta(x))
    def test_fixed_batch_learns_values_at_fame_learning_rate(self):
        torch.manual_seed(5);c=ValueConfig(loss='hl_gauss');m=build_fast(7,6,c)
        x=torch.randn(8,7,10,10);a=torch.arange(8)%6;y=torch.tensor([-2.,-1.,0.,.5,1.,2.,3.,5.])
        opt=torch.optim.Adam(m.parameters(),lr=1e-5)
        initial=float(((m(x)[torch.arange(8),a]-y)**2).mean().detach())
        for _ in range(600):
            opt.zero_grad();l,_=hl_gauss_loss(m.logits(x)[torch.arange(8),a],y,m);l.backward();opt.step()
        final=float(((m(x)[torch.arange(8),a]-y)**2).mean().detach())
        self.assertLess(final,initial*.5,(initial,final))

class HLGaussIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_seven_task_training_evaluation_rng_and_diagnostics(self):
        params=dict(seq=2,seed=2,t_steps=700,switch=100,warmstep=20,detection_step=5,
            size_fast2meta=20,size_meta=100,epoch_meta=1,batch_size=8,device='cpu',verbose=False,log_every=40,
            value_config=dataclasses.asdict(ValueConfig(loss='hl_gauss')))
        outputs=[]
        with tempfile.TemporaryDirectory() as temp,patch('fame_server.plots.plot_run'):
            for budget in [0,300]:
                root=Path(temp)/str(budget);root.mkdir();(root/'logs').mkdir()
                cfg=ScaleConfig(mode='none');json_write(root/'config.json',dict(training=params,scale=dataclasses.asdict(cfg)))
                monitor=Monitor(root,params,[42],budget,300,'cpu',save_buffers=True,snapshot_every=200)
                with working_dir(root):run_fame_td(**params,scale_config=cfg,monitor=monitor)
                b=load_checkpoint(root/'checkpoints/task_06_post.pt');outputs.append(b)
                self.assertEqual(b['model_specs']['fast']['kind'],'categorical')
                self.assertEqual(b['model_specs']['meta']['kind'],'scalar')
                self.assertGreater(b['value_support_counts'][0],0);self.assertEqual(b['value_support_counts'][1],0)
                import pandas as pd
                td=pd.read_csv(root/'logs/td.csv');self.assertTrue((td.scale==1).all())
                self.assertTrue((td.loss_td==td.loss_value_unscaled).all())
                self.assertTrue(np.isfinite(td.select_dtypes('number')).all().all())
                self.assertTrue((td.adam_update_norm>0).all())
                if budget:self.assertEqual(len(json.loads((root/'evaluation/task_06/fast_end.json').read_text())),3)
            for key in ['fast','meta']:
                for n in outputs[0][key]:self.assertTrue(torch.equal(outputs[0][key][n],outputs[1][key][n]),(key,n))

if __name__=='__main__':unittest.main()

import dataclasses,json,math,random,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from fame_server.scaling import ReturnScale,ScaleConfig
from fame_server.io_utils import json_write,working_dir,preserve_rng
from fame_server.monitor import Monitor
from fame_server.trainer import run_fame_td
from fame_server.evaluation import load_checkpoint,evaluate_model
from fame_server.envs import GAMES,REFERENCES,sequence_games
from fame_server.models import CNN

class ScalingTests(unittest.TestCase):
    def test_estimator_from_completed_trace(self):
        gamma=.9;s=ReturnScale(gamma,ScaleConfig(min_rewards=2,min_returns=2,smoothing=1,min_scale=.1))
        s.start_task(0);s.observe(0,False);s.observe(1,True)
        expected=math.sqrt(.25+gamma**2/4*((1+gamma**2)/2))
        self.assertAlmostEqual(s.raw_scale,expected);self.assertAlmostEqual(s.effective(),expected)
    def test_zero_rewards_stay_zero_and_floor_bounds_amplification(self):
        s=ReturnScale(.99,ScaleConfig(min_rewards=1,min_returns=1,smoothing=1));s.start_task(0)
        s.observe(0,True)
        self.assertAlmostEqual(s.effective(),.1);self.assertAlmostEqual(1/s.effective()**2,100)
        self.assertEqual(0/s.effective(),0)
    def test_censoring_does_not_create_terminal_return(self):
        s=ReturnScale(.99,ScaleConfig());s.start_task(0);s.observe(1,False);s.reset_trace()
        self.assertEqual(s.g.n,0);self.assertEqual(s.discarded_transitions,1)
        s.start_task(1);self.assertEqual(s.r.n,0);self.assertEqual(s.effective(),1)
    def test_batch_guard_does_not_double_count(self):
        s=ReturnScale(.99,ScaleConfig(min_rewards=1,min_returns=1,smoothing=1));s.start_task(0);s.observe(0,True)
        self.assertEqual(s.effective(torch.tensor([0.,2.])),1);self.assertEqual(s.r.n,1)
    def test_sequence_definition(self):
        self.assertEqual(sequence_games(0),['breakout','space_invaders','breakout','space_invaders','space_invaders','freeway','breakout'])
        self.assertEqual(sequence_games(2),['breakout','space_invaders','breakout','freeway','freeway','breakout','freeway'])
        self.assertEqual(sequence_games(4),['freeway','freeway','space_invaders','space_invaders','breakout','breakout','freeway'])

class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_evaluation_preserves_training_and_checkpoint_loading(self):
        # Same seven-task short training, with and without checkpoint evaluation.
        # Equality would fail if evaluation consumed a training RNG stream.
        params=dict(seq=2,seed=2,t_steps=700,switch=100,warmstep=20,detection_step=5,
            size_fast2meta=20,size_meta=100,epoch_meta=1,batch_size=8,device='cpu',verbose=False,log_every=40)
        states=[]
        with tempfile.TemporaryDirectory() as temp,patch('fame_server.plots.plot_run'):
            for budget in [0,300]:
                root=Path(temp)/str(budget);root.mkdir()
                (root/'logs').mkdir()
                json_write(root/'config.json',dict(training=params,scale=dataclasses.asdict(ScaleConfig())))
                m=Monitor(root,params,[42],budget,300,'cpu',save_buffers=True,snapshot_every=200)
                with working_dir(root):
                    result=run_fame_td(**params,scale_config=ScaleConfig(),monitor=m)
                checkpoint=load_checkpoint(root/'checkpoints/task_06_post.pt')
                states.append({k:{n:v.clone() for n,v in checkpoint[k].items()} for k in ['fast','meta']})
                self.assertEqual(checkpoint['step'],700)
                self.assertEqual(len(list((root/'checkpoints').glob('task_*_post.pt'))),7)
                data=np.load(root/'checkpoints/task_06_distillation_data.npz')
                self.assertEqual(data['current_states'].dtype,np.uint8)
                if budget:
                    rows=json.loads((root/'evaluation/task_06/meta_after.json').read_text())
                    for r in rows:self.assertAlmostEqual(r['normalized_percent'],100*r['mean_return']/REFERENCES[r['game']])
            for key in states[0]:
                for name in states[0][key]:self.assertTrue(torch.equal(states[0][key][name],states[1][key][name]),(key,name))

if __name__=='__main__':unittest.main()

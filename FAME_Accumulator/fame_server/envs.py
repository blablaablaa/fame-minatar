"""Use the six bundled original environment files; no ALE, ROMs or network needed."""
from pathlib import Path
import sys
VENDOR = Path(__file__).resolve().parents[1] / 'vendor' / 'minatar'
sys.path.insert(0, str(VENDOR))
from CL_envs import CL_envs_func_replacement
GAMES = ['breakout', 'space_invaders', 'freeway']
REFERENCES = {'breakout': 12.7, 'space_invaders': 30.9, 'freeway': 3.04}
def make_env(seq, game_id, seed, evaluation=False, seed_action_space=True):
    env=CL_envs_func_replacement(seq=seq,game_id=game_id,seed=seed,evaluation=evaluation)
    if seed_action_space: env.action_space.seed(seed + 100003 * game_id)
    return env
def sequence_games(seq):
    games=[]
    for task in range(7):
        e=make_env(seq,task,0);games.append(e.game_name);e.close()
    return games

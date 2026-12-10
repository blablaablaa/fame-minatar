from pathlib import Path
import json
import pandas as pd
from .envs import REFERENCES,GAMES
BASELINE={(0,1):[12.9,20.83,.95],(2,2):[13.56,15.82,2.70],(4,3):[13.02,21.03,1.75]}

def aggregate(root):
    root=Path(root);rows=[]
    for p in sorted(root.glob('seq*_seed*/evaluation/final_scores.csv')):
        run=p.parents[1]
        if not (run/'COMPLETE.json').exists():continue
        config=json.loads((run/'config.json').read_text());pair=(config['training']['seq'],config['training']['seed'])
        for protocol,file in [('multi_eval_seed_mean','final_scores.csv'),('eval_seed42','final_seed42.csv')]:
            table=pd.read_csv(p.parent/file)
            for r in table.to_dict('records'):
                rows.append(dict(seq=pair[0],seed=pair[1],method=config.get('method_label','FAME extension'),protocol=protocol,
                    game=r['game'],raw_return=r['mean_return'],reference=REFERENCES[r['game']],
                    normalized_percent=r['normalized_percent']))
        if pair in BASELINE:
            for game,score in zip(GAMES,BASELINE[pair]):
                rows.append(dict(seq=pair[0],seed=pair[1],method='User reproduction',protocol='reported_by_user',
                    game=game,raw_return=score,reference=REFERENCES[game],normalized_percent=100*score/REFERENCES[game]))
    if not rows:return
    a=pd.DataFrame(rows);a.to_csv(root/'comparison_per_game.csv',index=False)
    a.groupby(['seq','seed','method','protocol'],as_index=False).normalized_percent.mean().rename(
        columns={'normalized_percent':'mean_normalized_percent'}).to_csv(root/'comparison_overall.csv',index=False)
    a.groupby(['method','protocol','game'],as_index=False).agg(raw_return=('raw_return','mean'),
        normalized_percent=('normalized_percent','mean'),n_pairs=('seq','size')).to_csv(root/'average_per_game.csv',index=False)
    a.groupby(['method','protocol'],as_index=False).agg(mean_normalized_percent=('normalized_percent','mean'),
        game_run_entries=('seq','size')).to_csv(root/'average_overall.csv',index=False)

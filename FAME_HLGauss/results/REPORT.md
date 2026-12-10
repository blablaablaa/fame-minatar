# HL-Gauss versus reproduced FAME

| Game | Baseline raw | HL raw | Normalized gain (pp) |
|---|---:|---:|---:|
| breakout | 11.3373 | 9.4061 | -15.21 |
| space_invaders | 20.4947 | 24.0331 | +11.45 |
| freeway | 1.4889 | 4.5167 | +99.60 |

Mean normalized baseline: 68.19%.
Mean normalized HL-Gauss: 100.14%.

## Last acquisition and consolidation on each game

| Seq/seed | Game | Task | Fast gain | Meta gain |
|---|---|---:|---:|---:|
| 0/1 | breakout | 7 | -1.151 | -4.624 |
| 0/1 | space_invaders | 5 | +6.347 | +6.805 |
| 0/1 | freeway | 6 | +2.467 | +2.167 |
| 2/2 | breakout | 6 | -1.275 | +2.149 |
| 2/2 | space_invaders | 2 | -2.552 | +5.187 |
| 2/2 | freeway | 7 | +2.950 | +3.417 |
| 4/3 | breakout | 6 | -0.375 | -4.700 |
| 4/3 | space_invaders | 4 | +2.171 | +0.675 |
| 4/3 | freeway | 7 | +3.000 | +2.950 |

## Reading the outputs

- fast_gain compares fast policies BEFORE meta integration.
- meta_after_gain compares post-integration meta policies.
- integration_change = meta_after minus meta_before; meta_minus_fast is a different comparison.
- later_meta_change compares pre-integration meta with the preceding post-integration meta.
  The meta policy is normally frozen during fast training, so this is a consistency check, not a direct forgetting metric.
- First-task meta fitting is skipped in the inherited code; its integration_change is intentionally blank.
- evaluation_curves.csv includes all games at all boundaries: track meta_after across later tasks for retention.
- Log statistics summarize SAMPLED updates. Missing fields remain absent; zeros are not invented.
- CE loss magnitudes and MSE loss magnitudes are not directly comparable.
- Different sequence/seed pairs are paired replications, not fixed-sequence seed replication.
- These results locate improvements; they do not prove reward scale is the cause.

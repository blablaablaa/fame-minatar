# FAME on MinAtar

Reinforcement learning course project at IIIT Delhi. We reproduced FAME and studied how changing the fast learner's value loss affects performance and transfer to the meta learner across Breakout, Space Invaders, and Freeway.

| Folder | Contents |
| --- | --- |
| FAME_Server | FAME training and evaluation, including return-based TD-loss scaling |
| FAME_Accumulator | TD-loss scaling with a forward discounted accumulator |
| FAME_HLGauss | HL-Gauss value learning, scalar-MSE comparison, and diagnostics |

Across three matched runs, the final meta policy's mean normalized score was 68.19% for reproduced FAME and 100.14% for HL-Gauss. Freeway showed the largest gain.

[Original FAME implementation](https://github.com/datake/FAME)

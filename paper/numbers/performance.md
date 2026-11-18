# Performance numbers (recomputed from raw files)

Written by `scripts/paper_figures/numbers_performance.py`; do not edit by hand. Agents: CNN = `cnn`, LSTM = `lstm`, Attn = `attn_lstm_wide`. Return = points won minus lost (-21..+21). Final checkpoints unless stated.

## (a) Own-view return of every final model

Frozen evaluation, 30 games per model on its training view. Per-seed mean return (s1 / s2 / s3), mean over seeds, seeds that win (mean return > 0), per-seed share of games won.
Curriculum = clean model at 10M steps, then 5M steps on the target view.

| agent | recipe | view | return s1 / s2 / s3 | mean | seeds > 0 | games won s1 / s2 / s3 |
|---|---|---|---|---|---|---|
| CNN | scratch | Clean | +20.7 / +20.8 / +20.9 | +20.8 | 3/3 | 100% / 100% / 100% |
| CNN | scratch | Mask | +20.8 / +20.8 / +20.6 | +20.8 | 3/3 | 100% / 100% / 100% |
| CNN | scratch | Fog | +20.9 / +20.8 / +20.8 | +20.8 | 3/3 | 100% / 100% / 100% |
| CNN | scratch | Fog+Mask | +19.8 / +19.1 / +1.6 | +13.5 | 3/3 | 100% / 100% / 43% |
| LSTM | scratch | Clean | +20.9 / +20.8 / +20.8 | +20.8 | 3/3 | 100% / 100% / 100% |
| LSTM | scratch | Mask | +20.6 / +20.6 / +20.7 | +20.6 | 3/3 | 100% / 100% / 100% |
| LSTM | scratch | Fog | +20.8 / +19.9 / +20.7 | +20.4 | 3/3 | 100% / 100% / 100% |
| LSTM | scratch | Fog+Mask | +20.4 / +19.3 / +20.8 | +20.2 | 3/3 | 100% / 97% / 100% |
| Attn | scratch | Clean | +18.8 / +20.0 / +18.7 | +19.2 | 3/3 | 100% / 100% / 100% |
| Attn | scratch | Mask | +20.5 / +17.8 / +20.9 | +19.7 | 3/3 | 100% / 97% / 100% |
| Attn | scratch | Fog | +17.0 / +19.4 / +19.2 | +18.5 | 3/3 | 100% / 100% / 100% |
| Attn | scratch | Fog+Mask | +19.5 / -11.1 / -4.2 | +1.4 | 1/3 | 100% / 0% / 13% |
| CNN | curriculum | Mask | +20.6 / +20.9 / +20.7 | +20.7 | 3/3 | 100% / 100% / 100% |
| CNN | curriculum | Fog | +20.2 / +20.0 / +20.9 | +20.3 | 3/3 | 100% / 100% / 100% |
| CNN | curriculum | Fog+Mask | -14.6 / -16.1 / -15.8 | -15.5 | 0/3 | 0% / 0% / 0% |
| LSTM | curriculum | Mask | +20.7 / +20.9 / +20.5 | +20.7 | 3/3 | 100% / 100% / 100% |
| LSTM | curriculum | Fog | +18.7 / +19.6 / +18.6 | +19.0 | 3/3 | 100% / 100% / 97% |
| LSTM | curriculum | Fog+Mask | -3.8 / -9.5 / -13.5 | -8.9 | 0/3 | 33% / 0% / 0% |
| Attn | curriculum | Mask | +19.4 / +19.6 / +18.2 | +19.1 | 3/3 | 100% / 100% / 100% |
| Attn | curriculum | Fog | +19.3 / +20.7 / +19.0 | +19.7 | 3/3 | 100% / 100% / 100% |
| Attn | curriculum | Fog+Mask | +18.1 / +20.6 / +19.1 | +19.3 | 3/3 | 100% / 100% / 100% |

## (b) Cross-view matrix

Mean return over 3 seeds of each (agent, recipe, training view) on each evaluation view; own view in bold.

| agent | recipe | trained on | on Clean | on Mask | on Fog | on Fog+Mask |
|---|---|---|---|---|---|---|
| CNN | scratch | Clean | **+20.8** | +20.4 | -20.1 | -20.3 |
| CNN | scratch | Mask | +20.3 | **+20.8** | -19.8 | -20.0 |
| CNN | scratch | Fog | +12.2 | -20.8 | **+20.8** | -20.8 |
| CNN | scratch | Fog+Mask | -19.3 | -9.8 | -19.8 | **+13.5** |
| LSTM | scratch | Clean | **+20.8** | +4.9 | -20.2 | -20.9 |
| LSTM | scratch | Mask | +13.6 | **+20.6** | -20.7 | -20.4 |
| LSTM | scratch | Fog | -9.9 | -20.8 | **+20.4** | -20.7 |
| LSTM | scratch | Fog+Mask | -20.7 | -19.0 | -19.9 | **+20.2** |
| Attn | scratch | Clean | **+19.2** | -3.8 | -20.6 | -20.8 |
| Attn | scratch | Mask | +0.1 | **+19.7** | -20.7 | -20.6 |
| Attn | scratch | Fog | -17.5 | -20.8 | **+18.5** | -20.7 |
| Attn | scratch | Fog+Mask | -19.8 | -19.8 | -19.1 | **+1.4** |
| CNN | curriculum | Mask | +20.1 | **+20.7** | -20.6 | -20.6 |
| CNN | curriculum | Fog | +19.6 | +5.8 | **+20.3** | -20.2 |
| CNN | curriculum | Fog+Mask | -13.2 | -14.6 | -19.3 | **-15.5** |
| LSTM | curriculum | Mask | +17.6 | **+20.7** | -20.5 | -20.5 |
| LSTM | curriculum | Fog | +2.6 | -9.1 | **+19.0** | -20.6 |
| LSTM | curriculum | Fog+Mask | -10.4 | -8.3 | -20.4 | **-8.9** |
| Attn | curriculum | Mask | -8.0 | **+19.1** | -20.7 | -20.4 |
| Attn | curriculum | Fog | -14.2 | -19.4 | **+19.7** | -20.8 |
| Attn | curriculum | Fog+Mask | -20.6 | -20.0 | -20.7 | **+19.3** |

Per seed (s1 / s2 / s3):

| agent | recipe | trained on | on Clean | on Mask | on Fog | on Fog+Mask |
|---|---|---|---|---|---|---|
| CNN | scratch | Clean | +20.7 / +20.8 / +20.9 | +20.4 / +20.0 / +20.7 | -20.3 / -20.0 / -20.1 | -20.5 / -20.1 / -20.4 |
| CNN | scratch | Mask | +20.5 / +20.2 / +20.0 | +20.8 / +20.8 / +20.6 | -19.1 / -20.3 / -20.0 | -19.8 / -20.4 / -19.9 |
| CNN | scratch | Fog | +19.4 / +4.8 / +12.4 | -20.6 / -20.7 / -20.9 | +20.9 / +20.8 / +20.8 | -20.6 / -20.6 / -21.0 |
| CNN | scratch | Fog+Mask | -18.8 / -19.7 / -19.4 | -10.6 / -1.0 / -17.9 | -20.7 / -20.2 / -18.7 | +19.8 / +19.1 / +1.6 |
| LSTM | scratch | Clean | +20.9 / +20.8 / +20.8 | +18.8 / -10.9 / +6.8 | -20.1 / -19.7 / -20.7 | -20.7 / -20.9 / -21.0 |
| LSTM | scratch | Mask | +13.8 / +17.6 / +9.3 | +20.6 / +20.6 / +20.7 | -20.5 / -21.0 / -20.5 | -20.0 / -20.7 / -20.4 |
| LSTM | scratch | Fog | +0.8 / -19.7 / -10.8 | -20.5 / -21.0 / -21.0 | +20.8 / +19.9 / +20.7 | -20.0 / -21.0 / -21.0 |
| LSTM | scratch | Fog+Mask | -20.6 / -21.0 / -20.6 | -20.2 / -19.7 / -17.2 | -20.0 / -18.8 / -20.8 | +20.4 / +19.3 / +20.8 |
| Attn | scratch | Clean | +18.8 / +20.0 / +18.7 | +15.7 / -20.2 / -6.8 | -20.7 / -20.7 / -20.4 | -21.0 / -21.0 / -20.5 |
| Attn | scratch | Mask | -20.2 / +9.8 / +10.9 | +20.5 / +17.8 / +20.9 | -20.9 / -20.6 / -20.7 | -20.7 / -20.5 / -20.7 |
| Attn | scratch | Fog | -21.0 / -17.4 / -14.2 | -21.0 / -20.9 / -20.5 | +17.0 / +19.4 / +19.2 | -20.6 / -21.0 / -20.5 |
| Attn | scratch | Fog+Mask | -19.1 / -19.4 / -21.0 | -19.2 / -19.1 / -20.9 | -19.5 / -16.7 / -21.0 | +19.5 / -11.1 / -4.2 |
| CNN | curriculum | Mask | +20.0 / +20.4 / +19.9 | +20.6 / +20.9 / +20.7 | -20.6 / -20.5 / -20.6 | -20.5 / -20.6 / -20.6 |
| CNN | curriculum | Fog | +19.7 / +19.8 / +19.2 | +13.7 / +12.5 / -9.0 | +20.2 / +20.0 / +20.9 | -20.0 / -20.2 / -20.2 |
| CNN | curriculum | Fog+Mask | -3.1 / -18.1 / -18.4 | -9.1 / -17.2 / -17.4 | -19.8 / -19.2 / -19.1 | -14.6 / -16.1 / -15.8 |
| LSTM | curriculum | Mask | +16.6 / +18.1 / +18.2 | +20.7 / +20.9 / +20.5 | -20.6 / -20.3 / -20.6 | -20.2 / -20.5 / -20.7 |
| LSTM | curriculum | Fog | +3.7 / -2.0 / +6.2 | +5.3 / -16.3 / -16.4 | +18.7 / +19.6 / +18.6 | -20.6 / -21.0 / -20.3 |
| LSTM | curriculum | Fog+Mask | +3.6 / -20.1 / -14.5 | +5.1 / -19.0 / -10.9 | -20.3 / -20.4 / -20.6 | -3.8 / -9.5 / -13.5 |
| Attn | curriculum | Mask | +8.9 / -21.0 / -11.9 | +19.4 / +19.6 / +18.2 | -20.7 / -21.0 / -20.5 | -20.4 / -20.4 / -20.6 |
| Attn | curriculum | Fog | -18.2 / -19.8 / -4.7 | -18.1 / -20.9 / -19.2 | +19.3 / +20.7 / +19.0 | -20.7 / -20.9 / -20.6 |
| Attn | curriculum | Fog+Mask | -20.3 / -20.7 / -20.7 | -20.5 / -19.0 / -20.6 | -20.4 / -21.0 / -20.6 | +18.1 / +20.6 / +19.1 |

Summary (scratch models, means over seeds):
- Fog+Mask models on the three other views: -20.7 (LSTM on Clean) to -9.8 (CNN on Mask); per seed -21.0 to -1.0.
- Clean models on Fog and Fog+Mask: -20.9 (LSTM on Fog+Mask) to -20.1 (CNN on Fog).
- Clean models on Mask: -3.8 (Attn on Mask) to +20.4 (CNN on Mask).
- Fog models on Fog+Mask (only the opponent's paddle removed): -20.8 (CNN on Fog+Mask) to -20.7 (LSTM on Fog+Mask).
- Off-diagonal cells above 0: CNN Clean on Mask +20.4, CNN Mask on Clean +20.3, CNN Fog on Clean +12.2, LSTM Clean on Mask +4.9, LSTM Mask on Clean +13.6, Attn Mask on Clean +0.1.

## (c) Learning on Fog+Mask (training return, E14)

Training return averaged over the episodes that ended in each 0.5M-step bin of steps spent on Fog+Mask. A step is reported as the end of the first bin with a positive mean. "Stays" = the first bin after which every later bin is positive. Bins with fewer than 20 episodes (the handful of games logged after the last full bin) are ignored. Final = the last full bin. Curriculum runs have 5M steps on Fog+Mask, scratch runs 15M.

| agent | recipe | seed | first positive bin ends at | positive for good from | final training return (bin) |
|---|---|---|---|---|---|
| CNN | scratch | 1 | 9.5M | 9.5M | +19.1 (14.5-15.0M) |
| CNN | scratch | 2 | 9.0M | 9.0M | +18.6 (14.5-15.0M) |
| CNN | scratch | 3 | 11.0M | 11.0M | +1.3 (14.5-15.0M) |
| LSTM | scratch | 1 | 2.5M | 2.5M | +20.0 (14.5-15.0M) |
| LSTM | scratch | 2 | 3.0M | 3.0M | +20.5 (14.5-15.0M) |
| LSTM | scratch | 3 | 3.5M | 3.5M | +20.3 (14.5-15.0M) |
| Attn | scratch | 1 | 3.5M | 3.5M | +19.5 (14.5-15.0M) |
| Attn | scratch | 2 | - | never | -11.1 (14.5-15.0M) |
| Attn | scratch | 3 | - | never | -5.1 (14.5-15.0M) |
| CNN | curriculum | 1 | - | never | -15.2 (4.5-5.0M) |
| CNN | curriculum | 2 | - | never | -16.2 (4.5-5.0M) |
| CNN | curriculum | 3 | - | never | -16.1 (4.5-5.0M) |
| LSTM | curriculum | 1 | - | never | -5.5 (4.5-5.0M) |
| LSTM | curriculum | 2 | - | never | -9.8 (4.5-5.0M) |
| LSTM | curriculum | 3 | - | never | -14.3 (4.5-5.0M) |
| Attn | curriculum | 1 | 3.5M | 3.5M | +18.3 (4.5-5.0M) |
| Attn | curriculum | 2 | 2.0M | 2.0M | +20.5 (4.5-5.0M) |
| Attn | curriculum | 3 | 2.0M | 3.0M | +18.1 (4.5-5.0M) |

## (d) E6 controls: curriculum with the scratch budget

Frozen Fog+Mask return (30 games) after k million steps on Fog+Mask. `curriculum 15M` = `ft15M` (all weights from the clean model at 10M, then 15M steps on Fog+Mask with the scratch learning-rate schedule); `curriculum 15M, new LSTM` = `reinit_core` (clean encoder, fresh LSTM and heads). `curriculum 5M` = the curriculum of the main results (its 5M column is final.pt). Empty = no checkpoint evaluated. 0M of reinit_core = the starting model.

| agent | recipe | seed | 0M | 1M | 2M | 3M | 4M | 5M | 7.5M | 10M | 12.5M | 15M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN | scratch | 1 | -20.1 | -20.3 | -20.4 | -19.2 | -19.2 | -18.4 | -15.0 | +9.9 |  | +19.8 |
| CNN | scratch | 2 | -20.0 | -20.4 | -20.1 | -19.8 | -18.8 | -17.4 | -15.5 | +13.3 |  | +19.1 |
| CNN | scratch | 3 | -20.0 | -20.4 | -20.0 | -20.1 | -19.5 | -17.7 | -13.4 | +5.2 |  | +1.6 |
| CNN | scratch | mean | -20.0 | -20.4 | -20.1 | -19.7 | -19.2 | -17.8 | -14.6 | +9.5 |  | +13.5 |
| CNN | curriculum 5M | 1 | -20.4 | -19.5 | -17.4 | -17.6 | -17.6 | -14.6 |  |  |  |  |
| CNN | curriculum 5M | 2 | -20.7 | -18.6 | -18.5 | -17.7 | -17.4 | -16.1 |  |  |  |  |
| CNN | curriculum 5M | 3 | -20.9 | -19.5 | -19.6 | -18.2 | -17.4 | -15.8 |  |  |  |  |
| CNN | curriculum 5M | mean | -20.6 | -19.2 | -18.5 | -17.8 | -17.5 | -15.5 |  |  |  |  |
| CNN | curriculum 15M | 1 |  | -19.2 | -18.7 | -18.6 | -18.2 | -17.6 | -1.3 | +5.7 | +15.9 | +13.3 |
| CNN | curriculum 15M | 2 |  | -18.8 | -18.1 | -17.2 | -13.2 | -13.3 | +12.4 | +9.7 | +20.2 | +20.5 |
| CNN | curriculum 15M | 3 |  | -19.0 | -18.4 | -17.2 | -16.2 | -16.6 | -14.4 | +7.3 | +18.9 | +19.9 |
| CNN | curriculum 15M | mean |  | -19.0 | -18.4 | -17.7 | -15.9 | -15.8 | -1.1 | +7.6 | +18.3 | +17.9 |
| LSTM | scratch | 1 | -20.1 | -19.9 | -8.7 | +13.6 | +15.1 | +16.2 | +16.3 | +17.7 |  | +20.4 |
| LSTM | scratch | 2 | -20.1 | -20.4 | -8.2 | +13.7 | +14.3 | +18.8 | +19.5 | +17.3 |  | +19.3 |
| LSTM | scratch | 3 | -20.2 | -20.6 | -18.5 | -5.4 | +16.7 | +16.8 | +16.9 | +20.0 |  | +20.8 |
| LSTM | scratch | mean | -20.1 | -20.3 | -11.8 | +7.3 | +15.3 | +17.3 | +17.6 | +18.3 |  | +20.2 |
| LSTM | curriculum 5M | 1 | -20.7 | -15.3 | -13.4 | -12.2 | -8.8 | -3.8 |  |  |  |  |
| LSTM | curriculum 5M | 2 | -21.0 | -18.5 | -14.2 | -14.3 | -11.7 | -9.5 |  |  |  |  |
| LSTM | curriculum 5M | 3 | -20.9 | -18.2 | -16.6 | -15.1 | -15.0 | -13.5 |  |  |  |  |
| LSTM | curriculum 5M | mean | -20.9 | -17.3 | -14.7 | -13.9 | -11.8 | -8.9 |  |  |  |  |
| LSTM | curriculum 15M | 1 |  | -14.2 | +9.1 | +12.5 | +13.8 | +16.2 | +18.5 | +19.9 | +20.1 | +20.7 |
| LSTM | curriculum 15M | 2 |  | -17.3 | +13.8 | +17.9 | +18.4 | +19.5 | +19.0 | +17.6 | +20.4 | +20.9 |
| LSTM | curriculum 15M | 3 |  | -19.4 | -17.4 | -16.7 | -16.4 | -15.3 | -14.1 | +13.4 | +18.3 | +18.9 |
| LSTM | curriculum 15M | mean |  | -17.0 | +1.8 | +4.6 | +5.2 | +6.8 | +7.8 | +17.0 | +19.6 | +20.1 |
| LSTM | curriculum 15M, new LSTM | 1 | -20.2 | -16.2 | -13.3 | +15.2 | +13.2 | +17.2 | +17.8 | +18.8 | +19.2 | +20.0 |
| LSTM | curriculum 15M, new LSTM | 2 | -20.1 | -16.0 | +13.7 | +18.5 | +19.1 | +19.9 | +18.8 | +19.6 | +20.7 | +20.9 |
| LSTM | curriculum 15M, new LSTM | 3 | -20.1 | -17.6 | -15.9 | -16.8 | -14.5 | -15.5 | -13.8 | -9.8 | -4.8 | +0.2 |
| LSTM | curriculum 15M, new LSTM | mean | -20.1 | -16.6 | -5.2 | +5.7 | +5.9 | +7.2 | +7.6 | +9.5 | +11.7 | +13.7 |

## (e) Scripted reference players (E11) and the agents' own return rate

Scripted players on the same 30 evaluation games: share of balls returned (returned / (returned + missed)). The policies that do not look at the opponent's paddle give the same numbers on Fog and Fog+Mask (they see the same thing).

| player | view | share returned | returned / balls | mean return |
|---|---|---|---|---|
| copy the opponent's paddle | Fog | 0.549 | 767 / 1397 | -16.9 |
| go to the ball's last seen height | Fog | 0.660 | 1221 / 1851 | -20.8 |
| go to the ball's last seen height | Fog+Mask | 0.660 | 1221 / 1851 | -20.8 |
| track the ball (no fog) | Clean | 0.960 | 11613 / 12102 | -3.5 |
| extrapolate the ball's seen path | Fog | 0.880 | 3925 / 4458 | -15.5 |
| extrapolate the ball's seen path | Fog+Mask | 0.880 | 3925 / 4458 | -15.5 |

Trained agents on their own view: share of incoming balls returned in the untouched (`control`) branch of the memory-wipe experiment E4 (up to 20 incoming flights per game, 30 games, the same evaluation seeds). n/a = no file (E4 was not run on that model).

| agent | recipe | view | share returned s1 / s2 / s3 | mean |
|---|---|---|---|---|
| CNN | scratch | Clean | 0.982 / 0.997 / 0.995 | 0.991 |
| CNN | scratch | Fog | 0.987 / 0.992 / 0.997 | 0.992 |
| CNN | scratch | Fog+Mask | 0.932 / 0.928 / 0.792 | 0.884 |
| CNN | curriculum | Fog | n/a / n/a / n/a | n/a |
| CNN | curriculum | Fog+Mask | 0.450 / 0.417 / 0.553 | 0.473 |
| LSTM | scratch | Clean | 0.995 / 0.992 / 0.988 | 0.992 |
| LSTM | scratch | Fog | 0.990 / 0.948 / 0.993 | 0.977 |
| LSTM | scratch | Fog+Mask | 0.978 / 0.968 / 0.985 | 0.977 |
| LSTM | curriculum | Fog | n/a / n/a / n/a | n/a |
| LSTM | curriculum | Fog+Mask | 0.680 / 0.610 / 0.535 | 0.608 |
| Attn | scratch | Clean | 0.937 / 0.948 / 0.962 | 0.949 |
| Attn | scratch | Fog | 0.897 / 0.937 / 0.942 | 0.925 |
| Attn | scratch | Fog+Mask | 0.923 / 0.815 / 0.800 | 0.846 |
| Attn | curriculum | Fog | 0.912 / 0.987 / 0.942 | 0.947 |
| Attn | curriculum | Fog+Mask | 0.927 / 0.987 / 0.938 | 0.951 |

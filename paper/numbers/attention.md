# Attention agent (attn_lstm_wide): numbers behind Figure `attention` and Table `table_attention`

Written by `scripts/paper_figures/numbers_attention.py`; every number is recomputed from the raw files named there. Models: final checkpoints; scratch = 15M steps on the view, curriculum = clean model at 10M then 5M on the view. 'Fog entry' = the step the ball enters the agent's half (x >= 42); on Clean and Mask there is no fog and the same alignment marks the midline.

## Own-view frozen return (30 games, `evaluations/sweep_stochastic.jsonl`, final.pt)

| view | model | return | games |
|---|---|---|---|
| Clean | scratch s1 | +18.8 | 30 |
| Clean | scratch s2 | +20.0 | 30 |
| Clean | scratch s3 | +18.7 | 30 |
| Mask | scratch s1 | +20.5 | 30 |
| Mask | scratch s2 | +17.8 | 30 |
| Mask | scratch s3 | +20.9 | 30 |
| Mask | curriculum s1 | +19.4 | 30 |
| Mask | curriculum s2 | +19.6 | 30 |
| Mask | curriculum s3 | +18.2 | 30 |
| Fog | scratch s1 | +17.0 | 30 |
| Fog | scratch s2 | +19.4 | 30 |
| Fog | scratch s3 | +19.2 | 30 |
| Fog | curriculum s1 | +19.3 | 30 |
| Fog | curriculum s2 | +20.7 | 30 |
| Fog | curriculum s3 | +19.0 | 30 |
| Fog+Mask | scratch s1 | +19.5 | 30 |
| Fog+Mask | scratch s2 | -11.1 | 30 |
| Fog+Mask | scratch s3 | -4.2 | 30 |
| Fog+Mask | curriculum s1 | +18.1 | 30 |
| Fog+Mask | curriculum s2 | +20.6 | 30 |
| Fog+Mask | curriculum s3 | +19.1 | 30 |

## E13 attention over a flight (`analysis/attention_maps_attn_lstm_wide.json`)

Ball head: chosen on even flights by its weight on the ball's 3x3 cells 8-4 steps before fog entry; values on odd flights. Paddle head: chosen on even flights by its weight on the opponent paddle's cells in steps 1-8 after entry; values on odd flights. 'Before' = steps -8..-4, 'inside' = steps +1..+8 (for the ball the weight is on the cells of its true, hidden position). Mean = mean over the 8 heads, all returned flights. Head indices are 0-7.

| view | model | flights (even/odd) | ball head | ball head on ball: before / inside | mean heads on ball: before / inside | uniform ball | paddle head | paddle head on opp. paddle: before / inside | mean heads on opp. paddle: before / inside | uniform paddle |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean | scratch s1 | 604 (302/302) | 6 | 0.94 / 0.46 | 0.54 / 0.29 | 0.18 | 4 | 0.80 / 0.51 | 0.15 / 0.17 | 0.06 |
| Clean | scratch s2 | 606 (303/303) | 5 | 0.71 / 0.35 | 0.19 / 0.09 | 0.18 | 2 | 0.54 / 0.55 | 0.10 / 0.11 | 0.06 |
| Clean | scratch s3 | 784 (392/392) | 0 | 0.15 / 0.27 | 0.05 / 0.12 | 0.18 | 0 | 0.10 / 0.16 | 0.04 / 0.03 | 0.06 |
| Mask | scratch s1 | 1098 (549/549) | 0 | 0.96 / 0.81 | 0.41 / 0.35 | 0.18 | 3 | 0.03 / 0.37 | 0.04 / 0.09 | 0.06 |
| Mask | scratch s2 | 595 (298/297) | 2 | 0.14 / 0.05 | 0.05 / 0.09 | 0.18 | 2 | 0.21 / 0.32 | 0.04 / 0.05 | 0.06 |
| Mask | scratch s3 | 963 (482/481) | 0 | 0.72 / 0.80 | 0.21 / 0.34 | 0.18 | 7 | 0.07 / 0.12 | 0.08 / 0.03 | 0.06 |
| Mask | curriculum s1 | 691 (346/345) | 7 | 0.75 / 0.60 | 0.43 / 0.36 | 0.18 | 2 | 0.54 / 0.15 | 0.13 / 0.05 | 0.06 |
| Mask | curriculum s2 | 610 (305/305) | 5 | 0.92 / 0.25 | 0.30 / 0.11 | 0.18 | 5 | 0.00 / 0.12 | 0.03 / 0.04 | 0.06 |
| Mask | curriculum s3 | 731 (366/365) | 5 | 0.10 / 0.03 | 0.04 / 0.13 | 0.18 | 0 | 0.04 / 0.23 | 0.02 / 0.04 | 0.06 |
| Fog | scratch s1 | 663 (332/331) | 0 | 0.91 / 0.02 | 0.56 / 0.11 | 0.18 | 6 | 0.27 / 0.59 | 0.07 / 0.32 | 0.06 |
| Fog | scratch s2 | 633 (317/316) | 1 | 0.36 / 0.02 | 0.23 / 0.13 | 0.18 | 6 | 0.30 / 0.62 | 0.06 / 0.15 | 0.06 |
| Fog | scratch s3 | 747 (374/373) | 2 | 0.14 / 0.10 | 0.05 / 0.09 | 0.18 | 2 | 0.16 / 0.41 | 0.03 / 0.11 | 0.06 |
| Fog | curriculum s1 | 609 (305/304) | 6 | 0.82 / 0.03 | 0.61 / 0.11 | 0.18 | 0 | 0.20 / 0.75 | 0.18 / 0.29 | 0.06 |
| Fog | curriculum s2 | 650 (325/325) | 2 | 0.93 / 0.00 | 0.23 / 0.07 | 0.18 | 2 | 0.07 / 0.63 | 0.04 / 0.17 | 0.06 |
| Fog | curriculum s3 | 723 (362/361) | 5 | 0.18 / 0.01 | 0.06 / 0.10 | 0.18 | 0 | 0.07 / 0.34 | 0.04 / 0.06 | 0.06 |
| Fog+Mask | scratch s1 | 648 (324/324) | 3 | 0.83 / 0.02 | 0.27 / 0.16 | 0.18 | 6 | 0.26 / 0.28 | 0.17 / 0.13 | 0.06 |
| Fog+Mask | scratch s2 | 429 (215/214) | 5 | 0.12 / 0.09 | 0.04 / 0.05 | 0.18 | 2 | 0.39 / 0.35 | 0.07 / 0.06 | 0.06 |
| Fog+Mask | scratch s3 | 989 (495/494) | 0 | 0.68 / 0.19 | 0.31 / 0.13 | 0.18 | 3 | 0.36 / 0.29 | 0.15 / 0.09 | 0.06 |
| Fog+Mask | curriculum s1 | 669 (335/334) | 5 | 0.91 / 0.01 | 0.66 / 0.12 | 0.18 | 7 | 0.01 / 0.20 | 0.12 / 0.09 | 0.06 |
| Fog+Mask | curriculum s2 | 630 (315/315) | 5 | 0.97 / 0.26 | 0.28 / 0.07 | 0.18 | 2 | 0.00 / 0.30 | 0.01 / 0.06 | 0.06 |
| Fog+Mask | curriculum s3 | 782 (391/391) | 5 | 0.40 / 0.00 | 0.12 / 0.11 | 0.18 | 5 | 0.16 / 0.16 | 0.05 / 0.04 | 0.06 |

Fog+Mask winners (scratch s1, curriculum s1, curriculum s2, curriculum s3): ball head on the ball before the fog 0.40-0.97, inside 0.00-0.26. Fog models: paddle head on the opponent paddle inside the fog 0.34-0.75, before 0.07-0.30; mean over heads inside 0.06-0.32.

## E10 / E16 attention block (`analysis/attention_block.jsonl`, `analysis/attention_block_controls.jsonl`)

Each incoming flight is replayed from a snapshot; the block acts only while the ball is visible before the fog. Return rate = share of decided flights in which the ball is returned. Probe = ridge probe of the hidden ball's height from [h, c], fit on the model's own recorded games, error = mean absolute error (px) over the steps the ball is hidden in the agent's half. Mass = mean attention weight (mean over heads) the block removed per blocked step. control, ball blocked and ball erased are identical in the two files (checked); sham and the 2nd-seed control exist only in E10, matched block and erased+blocked only in E16 (run on Fog+Mask only).

| view | model | flights | control | control, 2nd action seed | ball blocked | sham (mirrored height) | matched block elsewhere | ball erased | erased + blocked | mass removed: ball / sham / matched | probe px: control / control, 2nd action seed / ball blocked / sham (mirrored height) / matched block elsewhere / ball erased / erased + blocked | probe CV R^2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fog | scratch s1 | 200 | 0.88 | 0.86 | 0.91 | 0.86 | n/a | 0.39 | n/a | n/a / n/a / n/a | 1.2 / 1.1 / 2.9 / 1.9 / n/a / 9.5 / n/a | 0.99 |
| Fog | scratch s2 | 200 | 0.97 | 0.96 | 0.92 | 0.97 | n/a | 0.83 | n/a | n/a / n/a / n/a | 0.6 / 0.6 / 2.9 / 0.7 / n/a / 9.8 / n/a | 0.99 |
| Fog | scratch s3 | 200 | 0.97 | 0.98 | 0.97 | 0.97 | n/a | 0.96 | n/a | n/a / n/a / n/a | 0.7 / 0.7 / 0.8 / 0.8 / n/a / 1.4 / n/a | 0.99 |
| Fog | curriculum s1 | 200 | 0.91 | 0.88 | 0.80 | 0.89 | n/a | 0.26 | n/a | n/a / n/a / n/a | 1.0 / 1.0 / 4.0 / 1.0 / n/a / 9.7 / n/a | 0.98 |
| Fog | curriculum s2 | 200 | 0.99 | 0.99 | 0.38 | 0.99 | n/a | 0.26 | n/a | n/a / n/a / n/a | 0.4 / 0.4 / 9.2 / 0.4 / n/a / 10.1 / n/a | 0.99 |
| Fog | curriculum s3 | 200 | 0.93 | 0.94 | 0.93 | 0.93 | n/a | 0.77 | n/a | n/a / n/a / n/a | 0.8 / 0.7 / 0.9 / 1.0 / n/a / 3.6 / n/a | 0.99 |
| Fog+Mask | scratch s1 | 200 | 0.98 | 0.97 | 0.32 | 0.98 | 0.96 | 0.15 | 0.11 | 0.22 / n/a / 0.22 | 1.2 / 1.2 / 13.2 / 1.3 / 1.9 / 17.5 / 21.8 | 0.90 |
| Fog+Mask | scratch s2 | 200 | 0.83 | 0.87 | 0.82 | 0.80 | 0.22 | 0.14 | 0.12 | 0.05 / n/a / 0.21 | 5.4 / 5.3 / 5.8 / 5.5 / 28.4 / 26.0 / 19.3 | 0.74 |
| Fog+Mask | scratch s3 | 200 | 0.76 | 0.79 | 0.37 | 0.75 | 0.53 | 0.12 | 0.26 | 0.32 / n/a / 0.30 | 4.3 / 4.2 / 19.1 / 4.7 / 7.7 / 71.5 / 49.9 | 0.87 |
| Fog+Mask | curriculum s1 | 200 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 0.05 | 0.05 | 0.42 / n/a / 0.13 | 0.8 / 0.8 / 11.4 / 1.5 / 2.8 / 12.2 / 12.7 | 0.95 |
| Fog+Mask | curriculum s2 | 200 | 1.00 | 1.00 | 0.21 | 1.00 | 1.00 | 0.11 | 0.10 | 0.23 / n/a / 0.23 | 0.7 / 0.7 / 14.6 / 0.7 / 0.8 / 19.8 / 20.2 | 0.98 |
| Fog+Mask | curriculum s3 | 200 | 0.98 | 0.96 | 0.89 | 0.98 | 0.76 | 0.11 | 0.10 | 0.12 / n/a / 0.24 | 1.0 / 1.0 / 5.8 / 1.1 / 19.4 / 26.8 / 27.0 | 0.96 |

Notes: branches shared by E10 and E16 agree exactly for every model. The sham block's removed mass is not stored in E10 (n/a). The matched block takes at least one cell, so when the ball's block holds little attention it removes more than the ball block (scratch s2), and when few attended cells are allowed it removes less (curriculum s1: 0.13 against 0.42). Removed mass is measured in each branch's own replay, so it can differ between branches.

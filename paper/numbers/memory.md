# Numbers of figure `memory` (E3, E3b, E4, E9)

Written by `scripts/paper_figures/numbers_memory.py` from the raw result files; do not edit by hand. Agents: cnn, lstm, attn_lstm_wide ("Attn"); final checkpoints only; 'curriculum' = fine-tune from the clean model at 10M steps, 5M steps on the view (for CNN and LSTM these are the original 5M fine-tunes, which fail on Fog+Mask; the paper's curriculum is the attention agent's). R^2 and return rates to two decimals, returns to one. 'mean' = mean over the seeds listed.

## (a) Linear probe of the ball's height in the agent's half (E3 trained, E3b untrained twin)

- Target: `probes.now` = the ball's *current* height at every step of every incoming pass through the agent's half (columns 42-71, exactly the fog). On Fog and Fog+Mask the ball is hidden on 0.948-0.981 of the probed steps (field `hidden_fraction`); on Clean and Mask it is visible, so those rows are a reference, not a memory test. The exit-height probe (`probes.exit`) is not used (unstable for Attn scratch Fog+Mask s3 in the twin file).
- Input: `memory` = LSTM state [h, c] (256 values) for LSTM and Attn, the 512 features of the 4-frame stack for the CNN; `random` = the same quantity from an untrained twin (same architecture, torch seed 0, random weights) fed the same frames and carrying its own memory (`random_control.py`).
- Fields: `r2` (all steps of the pass) and `r2_8_99` (steps 8 and later since the ball entered the agent's half; on the fogged views 8+ steps since it disappeared).
- Probe: ridge regression on standardised inputs, 5-fold cross-validation over games (30 games, 6 per fold), ridge penalty chosen from {0.1, 1, 10, 100, 1e3, 1e4} by an inner 4-fold split of the training games; R^2 of the out-of-fold predictions pooled over the 5 folds. Trained and twin probes draw their own fold split from the same seeded generator (different splits, same scheme).
- Rows: trained and twin from `analysis/probes_random.jsonl` where the model has a twin (its trained current-height probe is identical, to the last digit, to `analysis/probes.jsonl` for every such model); trained only from `analysis/probes.jsonl` otherwise (no twin for CNN/LSTM Clean and Mask models). `n` = probed steps (= all steps of all passes, 30 games); the size of the 8+ bin is not stored in the rows (the recordings are on the host only).
- Return = frozen own-view mean return, 30 games (`evaluations/sweep_stochastic.jsonl`, `checkpoint_file == final.pt`).

| model | view | seed | return | R^2 trained | R^2 trained 8+ | R^2 twin | R^2 twin 8+ | n steps | passes |
|---|---|---|---|---|---|---|---|---|---|
| CNN scratch | Clean | s1 | +20.7 | 0.95 | 0.95 | - | - | 10171 | 727 |
| CNN scratch | Clean | s2 | +20.8 | 0.98 | 0.99 | - | - | 10390 | 736 |
| CNN scratch | Clean | s3 | +20.9 | 0.97 | 0.97 | - | - | 9539 | 668 |
| **CNN scratch** | **Clean** | mean | +20.8 | 0.97 | 0.97 | - | - | | |
| LSTM scratch | Clean | s1 | +20.9 | 0.99 | 0.98 | - | - | 10807 | 767 |
| LSTM scratch | Clean | s2 | +20.8 | 0.98 | 0.98 | - | - | 9128 | 646 |
| LSTM scratch | Clean | s3 | +20.8 | 0.98 | 0.97 | - | - | 9165 | 640 |
| **LSTM scratch** | **Clean** | mean | +20.8 | 0.98 | 0.98 | - | - | | |
| Attn scratch | Clean | s1 | +18.8 | 0.98 | 0.98 | 0.98 | 0.98 | 9241 | 667 |
| Attn scratch | Clean | s2 | +20.0 | 0.98 | 0.98 | 0.99 | 0.98 | 9129 | 637 |
| Attn scratch | Clean | s3 | +18.7 | 0.99 | 0.98 | 0.97 | 0.98 | 11927 | 844 |
| **Attn scratch** | **Clean** | mean | +19.2 | 0.98 | 0.98 | 0.98 | 0.98 | | |
| CNN scratch | Mask | s1 | +20.8 | 0.98 | 0.98 | - | - | 8980 | 634 |
| CNN scratch | Mask | s2 | +20.8 | 0.97 | 0.97 | - | - | 11025 | 782 |
| CNN scratch | Mask | s3 | +20.6 | 0.95 | 0.94 | - | - | 9938 | 709 |
| **CNN scratch** | **Mask** | mean | +20.8 | 0.97 | 0.96 | - | - | | |
| CNN curriculum | Mask | s1 | +20.6 | 0.94 | 0.94 | - | - | 10217 | 724 |
| CNN curriculum | Mask | s2 | +20.9 | 0.97 | 0.98 | - | - | 10203 | 723 |
| CNN curriculum | Mask | s3 | +20.7 | 0.95 | 0.94 | - | - | 10323 | 724 |
| **CNN curriculum** | **Mask** | mean | +20.7 | 0.95 | 0.95 | - | - | | |
| LSTM scratch | Mask | s1 | +20.6 | 0.98 | 0.98 | - | - | 9445 | 674 |
| LSTM scratch | Mask | s2 | +20.6 | 0.99 | 0.98 | - | - | 11403 | 816 |
| LSTM scratch | Mask | s3 | +20.7 | 0.98 | 0.97 | - | - | 10661 | 757 |
| **LSTM scratch** | **Mask** | mean | +20.6 | 0.98 | 0.98 | - | - | | |
| LSTM curriculum | Mask | s1 | +20.7 | 0.98 | 0.98 | - | - | 10487 | 748 |
| LSTM curriculum | Mask | s2 | +20.9 | 0.99 | 0.99 | - | - | 8944 | 632 |
| LSTM curriculum | Mask | s3 | +20.5 | 0.98 | 0.97 | - | - | 9103 | 636 |
| **LSTM curriculum** | **Mask** | mean | +20.7 | 0.98 | 0.98 | - | - | | |
| Attn scratch | Mask | s1 | +20.5 | 1.00 | 0.99 | 0.98 | 0.96 | 15483 | 1103 |
| Attn scratch | Mask | s2 | +17.8 | 0.95 | 0.95 | 0.94 | 0.93 | 9371 | 674 |
| Attn scratch | Mask | s3 | +20.9 | 0.99 | 0.99 | 0.95 | 0.93 | 13891 | 967 |
| **Attn scratch** | **Mask** | mean | +19.7 | 0.98 | 0.98 | 0.96 | 0.94 | | |
| Attn curriculum | Mask | s1 | +19.4 | 0.99 | 0.99 | 0.97 | 0.97 | 10113 | 730 |
| Attn curriculum | Mask | s2 | +19.6 | 0.99 | 0.99 | 0.95 | 0.93 | 9111 | 652 |
| Attn curriculum | Mask | s3 | +18.2 | 0.98 | 0.98 | 0.95 | 0.95 | 11389 | 812 |
| **Attn curriculum** | **Mask** | mean | +19.1 | 0.99 | 0.98 | 0.95 | 0.95 | | |
| CNN scratch | Fog | s1 | +20.9 | 0.96 | 0.97 | 0.99 | 0.98 | 9148 | 637 |
| CNN scratch | Fog | s2 | +20.8 | 0.93 | 0.97 | 0.99 | 0.99 | 8930 | 638 |
| CNN scratch | Fog | s3 | +20.8 | 0.73 | 0.96 | 0.98 | 0.98 | 9110 | 633 |
| **CNN scratch** | **Fog** | mean | +20.8 | 0.87 | 0.97 | 0.99 | 0.98 | | |
| CNN curriculum | Fog | s1 | +20.2 | 0.83 | 0.89 | 0.97 | 0.98 | 9446 | 671 |
| CNN curriculum | Fog | s2 | +20.0 | 0.94 | 0.94 | 0.98 | 0.99 | 9409 | 675 |
| CNN curriculum | Fog | s3 | +20.9 | 0.97 | 0.97 | 0.99 | 0.99 | 9156 | 648 |
| **CNN curriculum** | **Fog** | mean | +20.3 | 0.91 | 0.93 | 0.98 | 0.99 | | |
| LSTM scratch | Fog | s1 | +20.8 | 0.99 | 0.98 | 0.99 | 0.98 | 9075 | 632 |
| LSTM scratch | Fog | s2 | +19.9 | 0.99 | 0.99 | 0.98 | 0.97 | 9007 | 634 |
| LSTM scratch | Fog | s3 | +20.7 | 0.98 | 0.98 | 0.98 | 0.98 | 9324 | 649 |
| **LSTM scratch** | **Fog** | mean | +20.4 | 0.99 | 0.98 | 0.98 | 0.98 | | |
| LSTM curriculum | Fog | s1 | +18.7 | 0.97 | 0.96 | 0.99 | 0.99 | 9400 | 675 |
| LSTM curriculum | Fog | s2 | +19.6 | 0.97 | 0.96 | 0.98 | 0.96 | 9114 | 640 |
| LSTM curriculum | Fog | s3 | +18.6 | 0.96 | 0.95 | 0.98 | 0.98 | 9397 | 671 |
| **LSTM curriculum** | **Fog** | mean | +19.0 | 0.97 | 0.96 | 0.98 | 0.98 | | |
| Attn scratch | Fog | s1 | +17.0 | 0.98 | 0.99 | 0.98 | 0.98 | 10859 | 777 |
| Attn scratch | Fog | s2 | +19.4 | 0.99 | 0.99 | 0.96 | 0.95 | 9341 | 675 |
| Attn scratch | Fog | s3 | +19.2 | 0.99 | 0.99 | 0.98 | 0.97 | 11046 | 794 |
| **Attn scratch** | **Fog** | mean | +18.5 | 0.99 | 0.99 | 0.97 | 0.97 | | |
| Attn curriculum | Fog | s1 | +19.3 | 0.98 | 0.97 | 0.97 | 0.97 | 9185 | 659 |
| Attn curriculum | Fog | s2 | +20.7 | 0.99 | 0.99 | 0.98 | 0.98 | 9383 | 657 |
| Attn curriculum | Fog | s3 | +19.0 | 0.99 | 0.99 | 0.97 | 0.97 | 10907 | 779 |
| **Attn curriculum** | **Fog** | mean | +19.7 | 0.99 | 0.98 | 0.97 | 0.97 | | |
| CNN scratch | Fog+Mask | s1 | +19.8 | 0.77 | 0.57 | 0.73 | 0.55 | 9716 | 689 |
| CNN scratch | Fog+Mask | s2 | +19.1 | 0.72 | 0.50 | 0.68 | 0.50 | 9493 | 673 |
| CNN scratch | Fog+Mask | s3 | +1.6 | 0.54 | 0.40 | 0.48 | 0.39 | 8220 | 619 |
| **CNN scratch** | **Fog+Mask** | mean | +13.5 | 0.68 | 0.49 | 0.63 | 0.48 | | |
| CNN curriculum | Fog+Mask | s1 | -14.6 | 0.31 | 0.05 | 0.30 | 0.08 | 7068 | 580 |
| CNN curriculum | Fog+Mask | s2 | -16.1 | 0.29 | -0.02 | 0.31 | 0.05 | 5011 | 408 |
| CNN curriculum | Fog+Mask | s3 | -15.8 | 0.33 | 0.23 | 0.36 | 0.31 | 9269 | 752 |
| **CNN curriculum** | **Fog+Mask** | mean | -15.5 | 0.31 | 0.08 | 0.32 | 0.15 | | |
| LSTM scratch | Fog+Mask | s1 | +20.4 | 0.91 | 0.87 | 0.66 | 0.58 | 9380 | 652 |
| LSTM scratch | Fog+Mask | s2 | +19.3 | 0.98 | 0.97 | 0.71 | 0.38 | 11316 | 791 |
| LSTM scratch | Fog+Mask | s3 | +20.8 | 0.82 | 0.87 | 0.67 | 0.57 | 8933 | 638 |
| **LSTM scratch** | **Fog+Mask** | mean | +20.2 | 0.90 | 0.90 | 0.68 | 0.51 | | |
| LSTM curriculum | Fog+Mask | s1 | -3.8 | 0.71 | 0.57 | 0.37 | 0.11 | 13360 | 986 |
| LSTM curriculum | Fog+Mask | s2 | -9.5 | 0.80 | 0.61 | 0.37 | 0.05 | 10876 | 863 |
| LSTM curriculum | Fog+Mask | s3 | -13.5 | 0.60 | 0.43 | 0.35 | 0.08 | 8916 | 722 |
| **LSTM curriculum** | **Fog+Mask** | mean | -8.9 | 0.70 | 0.53 | 0.36 | 0.08 | | |
| Attn scratch | Fog+Mask | s1 | +19.5 | 0.89 | 0.80 | 0.73 | 0.64 | 9551 | 676 |
| Attn scratch | Fog+Mask | s2 | -11.1 | 0.72 | 0.62 | 0.38 | 0.10 | 8585 | 654 |
| Attn scratch | Fog+Mask | s3 | -4.2 | 0.87 | 0.87 | 0.31 | 0.22 | 19732 | 1486 |
| **Attn scratch** | **Fog+Mask** | mean | +1.4 | 0.83 | 0.76 | 0.47 | 0.32 | | |
| **Attn scratch** | **Fog+Mask** | mean of winning seeds (1) | +19.5 | 0.89 | 0.80 | 0.73 | 0.64 | | |
| Attn curriculum | Fog+Mask | s1 | +18.1 | 0.94 | 0.92 | 0.54 | 0.51 | 10229 | 731 |
| Attn curriculum | Fog+Mask | s2 | +20.6 | 0.98 | 0.97 | 0.83 | 0.70 | 9058 | 637 |
| Attn curriculum | Fog+Mask | s3 | +19.1 | 0.92 | 0.93 | 0.39 | 0.19 | 11638 | 825 |
| **Attn curriculum** | **Fog+Mask** | mean | +19.3 | 0.95 | 0.94 | 0.59 | 0.47 | | |

## (b) Memory wipe (E4)

- Source: `analysis/interventions/<run>__final.json`, field `totals[branch].return_rate` = returned / (returned + missed). Each incoming ball of the 30 evaluation games (own view) is replayed from an emulator snapshot taken when it first reaches x >= 30, under each branch.
- Branches: `control` (no wipe); `wipe_before` (at the snapshot, ball still visible in the enemy half); `wipe_entry` (when the ball first reaches x >= 42, the fog's first column); `wipe_mid` (7 steps later). Recurrent agents: LSTM state set to zero once. CNN: every frame of its 4-frame stack replaced by the newest frame for 4 consecutive steps.
- Replays per model and branch: 600 (20 incoming balls per game, the cap, x 30 games); undecided replays: 0 in all files.
- Noise floor: `control_b` replays the control with a different action seed. Max |control - control_b| = 0.037 over all 51 models (lstm curriculum Fog+Mask s1); 0.015 over the 24 models of the figure (Fog and Fog+Mask; CNN, LSTM, Attn scratch, Attn curriculum).
- No wipe file exists for the CNN and LSTM fine-tunes on Fog and Mask, nor for any Clean fine-tune (none was trained).

| model | view | seed | return | no wipe | 2nd untouched | abs. diff | before fog | at fog entry | 7 steps in |
|---|---|---|---|---|---|---|---|---|---|
| CNN scratch | Clean | s1 | +20.7 | 0.98 | 0.99 | 0.01 | 0.98 | 0.99 | 0.84 |
| CNN scratch | Clean | s2 | +20.8 | 1.00 | 1.00 | 0.00 | 1.00 | 0.99 | 0.76 |
| CNN scratch | Clean | s3 | +20.9 | 0.99 | 0.99 | 0.01 | 0.99 | 0.99 | 0.59 |
| **CNN scratch** | **Clean** | mean | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.73 |
| LSTM scratch | Clean | s1 | +20.9 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.99 |
| LSTM scratch | Clean | s2 | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.99 |
| LSTM scratch | Clean | s3 | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.98 | 0.96 |
| **LSTM scratch** | **Clean** | mean | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.98 | 0.98 |
| Attn scratch | Clean | s1 | +18.8 | 0.94 | 0.93 | 0.01 | 0.92 | 0.91 | 0.72 |
| Attn scratch | Clean | s2 | +20.0 | 0.95 | 0.95 | 0.00 | 0.38 | 0.39 | 0.30 |
| Attn scratch | Clean | s3 | +18.7 | 0.96 | 0.95 | 0.01 | 0.74 | 0.37 | 0.59 |
| **Attn scratch** | **Clean** | mean | +19.2 | 0.95 | 0.94 | 0.01 | 0.68 | 0.56 | 0.54 |
| CNN scratch | Mask | s1 | +20.8 | 1.00 | 1.00 | 0.00 | 1.00 | 0.99 | 0.97 |
| CNN scratch | Mask | s2 | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.90 |
| CNN scratch | Mask | s3 | +20.6 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.90 |
| **CNN scratch** | **Mask** | mean | +20.8 | 0.99 | 1.00 | 0.00 | 0.99 | 0.99 | 0.92 |
| LSTM scratch | Mask | s1 | +20.6 | 0.98 | 0.98 | 0.00 | 0.98 | 0.98 | 0.97 |
| LSTM scratch | Mask | s2 | +20.6 | 0.99 | 0.99 | 0.01 | 0.97 | 0.99 | 0.99 |
| LSTM scratch | Mask | s3 | +20.7 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.99 |
| **LSTM scratch** | **Mask** | mean | +20.6 | 0.99 | 0.99 | 0.00 | 0.98 | 0.99 | 0.99 |
| Attn scratch | Mask | s1 | +20.5 | 1.00 | 1.00 | 0.00 | 1.00 | 0.98 | 0.91 |
| Attn scratch | Mask | s2 | +17.8 | 0.91 | 0.90 | 0.00 | 0.69 | 0.59 | 0.90 |
| Attn scratch | Mask | s3 | +20.9 | 1.00 | 1.00 | 0.00 | 0.98 | 0.94 | 0.81 |
| **Attn scratch** | **Mask** | mean | +19.7 | 0.97 | 0.97 | 0.00 | 0.89 | 0.84 | 0.87 |
| Attn curriculum | Mask | s1 | +19.4 | 0.96 | 0.95 | 0.00 | 0.93 | 0.93 | 0.87 |
| Attn curriculum | Mask | s2 | +19.6 | 0.92 | 0.92 | 0.00 | 0.81 | 0.41 | 0.47 |
| Attn curriculum | Mask | s3 | +18.2 | 0.93 | 0.93 | 0.00 | 0.79 | 0.75 | 0.69 |
| **Attn curriculum** | **Mask** | mean | +19.1 | 0.94 | 0.94 | 0.00 | 0.84 | 0.70 | 0.68 |
| CNN scratch | Fog | s1 | +20.9 | 0.99 | 0.99 | 0.00 | 0.99 | 0.98 | 0.84 |
| CNN scratch | Fog | s2 | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.99 | 0.91 |
| CNN scratch | Fog | s3 | +20.8 | 1.00 | 0.99 | 0.00 | 0.99 | 0.97 | 0.84 |
| **CNN scratch** | **Fog** | mean | +20.8 | 0.99 | 0.99 | 0.00 | 0.99 | 0.98 | 0.86 |
| LSTM scratch | Fog | s1 | +20.8 | 0.99 | 0.99 | 0.01 | 0.99 | 0.90 | 0.94 |
| LSTM scratch | Fog | s2 | +19.9 | 0.95 | 0.95 | 0.00 | 0.94 | 0.70 | 0.93 |
| LSTM scratch | Fog | s3 | +20.7 | 0.99 | 0.99 | 0.00 | 0.99 | 0.96 | 0.98 |
| **LSTM scratch** | **Fog** | mean | +20.4 | 0.98 | 0.98 | 0.00 | 0.98 | 0.85 | 0.95 |
| Attn scratch | Fog | s1 | +17.0 | 0.90 | 0.91 | 0.01 | 0.66 | 0.72 | 0.27 |
| Attn scratch | Fog | s2 | +19.4 | 0.94 | 0.94 | 0.01 | 0.69 | 0.23 | 0.27 |
| Attn scratch | Fog | s3 | +19.2 | 0.94 | 0.95 | 0.01 | 0.81 | 0.56 | 0.80 |
| **Attn scratch** | **Fog** | mean | +18.5 | 0.92 | 0.93 | 0.01 | 0.72 | 0.50 | 0.45 |
| Attn curriculum | Fog | s1 | +19.3 | 0.91 | 0.91 | 0.01 | 0.89 | 0.65 | 0.45 |
| Attn curriculum | Fog | s2 | +20.7 | 0.99 | 0.99 | 0.01 | 0.56 | 0.26 | 0.20 |
| Attn curriculum | Fog | s3 | +19.0 | 0.94 | 0.94 | 0.01 | 0.76 | 0.45 | 0.34 |
| **Attn curriculum** | **Fog** | mean | +19.7 | 0.95 | 0.94 | 0.01 | 0.73 | 0.45 | 0.33 |
| CNN scratch | Fog+Mask | s1 | +19.8 | 0.93 | 0.94 | 0.01 | 0.92 | 0.90 | 0.93 |
| CNN scratch | Fog+Mask | s2 | +19.1 | 0.93 | 0.93 | 0.00 | 0.93 | 0.93 | 0.93 |
| CNN scratch | Fog+Mask | s3 | +1.6 | 0.79 | 0.80 | 0.01 | 0.79 | 0.78 | 0.78 |
| **CNN scratch** | **Fog+Mask** | mean | +13.5 | 0.88 | 0.89 | 0.00 | 0.88 | 0.87 | 0.88 |
| CNN curriculum | Fog+Mask | s1 | -14.6 | 0.45 | 0.47 | 0.02 | 0.44 | 0.46 | 0.45 |
| CNN curriculum | Fog+Mask | s2 | -16.1 | 0.42 | 0.43 | 0.01 | 0.40 | 0.39 | 0.40 |
| CNN curriculum | Fog+Mask | s3 | -15.8 | 0.55 | 0.55 | 0.00 | 0.55 | 0.54 | 0.54 |
| **CNN curriculum** | **Fog+Mask** | mean | -15.5 | 0.47 | 0.48 | 0.01 | 0.46 | 0.46 | 0.46 |
| LSTM scratch | Fog+Mask | s1 | +20.4 | 0.98 | 0.98 | 0.00 | 0.94 | 0.58 | 0.17 |
| LSTM scratch | Fog+Mask | s2 | +19.3 | 0.97 | 0.97 | 0.00 | 0.96 | 0.20 | 0.21 |
| LSTM scratch | Fog+Mask | s3 | +20.8 | 0.98 | 0.99 | 0.01 | 0.99 | 0.13 | 0.13 |
| **LSTM scratch** | **Fog+Mask** | mean | +20.2 | 0.98 | 0.98 | 0.00 | 0.97 | 0.30 | 0.17 |
| LSTM curriculum | Fog+Mask | s1 | -3.8 | 0.68 | 0.72 | 0.04 | 0.54 | 0.38 | 0.43 |
| LSTM curriculum | Fog+Mask | s2 | -9.5 | 0.61 | 0.60 | 0.01 | 0.48 | 0.32 | 0.39 |
| LSTM curriculum | Fog+Mask | s3 | -13.5 | 0.54 | 0.54 | 0.01 | 0.39 | 0.40 | 0.43 |
| **LSTM curriculum** | **Fog+Mask** | mean | -8.9 | 0.61 | 0.62 | 0.02 | 0.47 | 0.37 | 0.42 |
| Attn scratch | Fog+Mask | s1 | +19.5 | 0.92 | 0.93 | 0.01 | 0.84 | 0.19 | 0.10 |
| Attn scratch | Fog+Mask | s2 | -11.1 | 0.81 | 0.82 | 0.01 | 0.61 | 0.20 | 0.25 |
| Attn scratch | Fog+Mask | s3 | -4.2 | 0.80 | 0.80 | 0.00 | 0.23 | 0.19 | 0.16 |
| **Attn scratch** | **Fog+Mask** | mean | +1.4 | 0.85 | 0.85 | 0.01 | 0.56 | 0.19 | 0.17 |
| **Attn scratch** | **Fog+Mask** | mean of winning seeds (1) | +19.5 | 0.92 | 0.93 | 0.01 | 0.84 | 0.19 | 0.10 |
| Attn curriculum | Fog+Mask | s1 | +18.1 | 0.93 | 0.92 | 0.00 | 0.83 | 0.07 | 0.19 |
| Attn curriculum | Fog+Mask | s2 | +20.6 | 0.99 | 0.98 | 0.01 | 0.69 | 0.04 | 0.14 |
| Attn curriculum | Fog+Mask | s3 | +19.1 | 0.94 | 0.95 | 0.02 | 0.80 | 0.25 | 0.45 |
| **Attn curriculum** | **Fog+Mask** | mean | +19.3 | 0.95 | 0.95 | 0.01 | 0.77 | 0.12 | 0.26 |

## (c) LSTM memory timescales (E9)

- Source: `analysis/rollout_summary.jsonl`, block `gates` (own-view recordings of the final checkpoints). Forget gates f are recomputed from the checkpoint's LSTM weights on the recorded encoder features and the previous step's h; per unit, mean f over the steps, half-life = ln 0.5 / ln(mean f) steps. `top10` = mean half-life of the 10 slowest of the 128 units; `f>0.9` = number of units whose mean f exceeds 0.9. Field `all` = every recorded step; `window` = only steps with the ball in the agent's half.
- **Attn: not available.** The attn_lstm_wide recordings hold no encoder features (its LSTM input is the attention read-out), so `summarize_rollouts.py` computed no `gates` block for any Attn model.

| model | view | seed | return | top10 half-life, all steps | top10 half-life, ball in agent's half | units f>0.9 | median half-life |
|---|---|---|---|---|---|---|---|
| LSTM scratch | Clean | s1 | +20.9 | 1.01e+05 | 3.77e+05 | 28 | 0.86 |
| LSTM scratch | Clean | s2 | +20.8 | 1.08e+05 | 1.15e+05 | 14 | 0.60 |
| LSTM scratch | Clean | s3 | +20.8 | 5.47e+05 | 6.66e+05 | 18 | 0.79 |
| LSTM scratch | Mask | s1 | +20.6 | 461.8 | 8.12e+04 | 14 | 0.88 |
| LSTM scratch | Mask | s2 | +20.6 | 1.97e+04 | 2.01e+04 | 11 | 0.67 |
| LSTM scratch | Mask | s3 | +20.7 | 47.1 | 167.0 | 14 | 0.89 |
| LSTM curriculum | Mask | s1 | +20.7 | 7.83e+03 | 2.2e+05 | 24 | 0.99 |
| LSTM curriculum | Mask | s2 | +20.9 | 1.24e+03 | 1.33e+04 | 17 | 0.80 |
| LSTM curriculum | Mask | s3 | +20.5 | 2.26e+05 | 5.2e+05 | 19 | 0.80 |
| LSTM scratch | Fog | s1 | +20.8 | 1.4e+03 | 8.6e+04 | 17 | 1.09 |
| LSTM scratch | Fog | s2 | +19.9 | 344.0 | 1.02e+04 | 13 | 0.95 |
| LSTM scratch | Fog | s3 | +20.7 | 40.8 | 31.1 | 9 | 0.82 |
| LSTM curriculum | Fog | s1 | +18.7 | 1.01e+05 | 5.18e+05 | 28 | 0.87 |
| LSTM curriculum | Fog | s2 | +19.6 | 5.92e+03 | 1.47e+05 | 22 | 0.76 |
| LSTM curriculum | Fog | s3 | +18.6 | 4.66e+05 | 6.84e+05 | 20 | 0.78 |
| LSTM scratch | Fog+Mask | s1 | +20.4 | 18.5 | 20.2 | 10 | 0.98 |
| LSTM scratch | Fog+Mask | s2 | +19.3 | 16.5 | 17.5 | 13 | 0.85 |
| LSTM scratch | Fog+Mask | s3 | +20.8 | 8.3 | 4.1 | 6 | 0.60 |
| LSTM curriculum | Fog+Mask | s1 | -3.8 | 1.24e+04 | 4.74e+03 | 30 | 0.82 |
| LSTM curriculum | Fog+Mask | s2 | -9.5 | 199.1 | 212.0 | 18 | 0.91 |
| LSTM curriculum | Fog+Mask | s3 | -13.5 | 4.67e+05 | 5.1e+05 | 29 | 0.87 |

## (d) Own-view returns of every model above

Frozen evaluation, 30 games, stochastic policy, environment seeds 10000-10029 (`evaluations/sweep_stochastic.jsonl`, rows with `checkpoint_file == final.pt` and `eval_view == train_view`). 'Wins' = games won of 30. A model *wins its view* here if its mean return is > 0. The returns are also in the `return` column of every table above.

| model | view | s1 | s2 | s3 | mean | games won (s1/s2/s3) |
|---|---|---|---|---|---|---|
| CNN scratch | Clean | +20.7 | +20.8 | +20.9 | +20.8 | 30/30/30 |
| LSTM scratch | Clean | +20.9 | +20.8 | +20.8 | +20.8 | 30/30/30 |
| Attn scratch | Clean | +18.8 | +20.0 | +18.7 | +19.2 | 30/30/30 |
| CNN scratch | Mask | +20.8 | +20.8 | +20.6 | +20.8 | 30/30/30 |
| CNN curriculum | Mask | +20.6 | +20.9 | +20.7 | +20.7 | 30/30/30 |
| LSTM scratch | Mask | +20.6 | +20.6 | +20.7 | +20.6 | 30/30/30 |
| LSTM curriculum | Mask | +20.7 | +20.9 | +20.5 | +20.7 | 30/30/30 |
| Attn scratch | Mask | +20.5 | +17.8 | +20.9 | +19.7 | 30/29/30 |
| Attn curriculum | Mask | +19.4 | +19.6 | +18.2 | +19.1 | 30/30/30 |
| CNN scratch | Fog | +20.9 | +20.8 | +20.8 | +20.8 | 30/30/30 |
| CNN curriculum | Fog | +20.2 | +20.0 | +20.9 | +20.3 | 30/30/30 |
| LSTM scratch | Fog | +20.8 | +19.9 | +20.7 | +20.4 | 30/30/30 |
| LSTM curriculum | Fog | +18.7 | +19.6 | +18.6 | +19.0 | 30/30/29 |
| Attn scratch | Fog | +17.0 | +19.4 | +19.2 | +18.5 | 30/30/30 |
| Attn curriculum | Fog | +19.3 | +20.7 | +19.0 | +19.7 | 30/30/30 |
| CNN scratch | Fog+Mask | +19.8 | +19.1 | +1.6 | +13.5 | 30/30/13 |
| CNN curriculum | Fog+Mask | -14.6 | -16.1 | -15.8 | -15.5 | 0/0/0 |
| LSTM scratch | Fog+Mask | +20.4 | +19.3 | +20.8 | +20.2 | 30/29/30 |
| LSTM curriculum | Fog+Mask | -3.8 | -9.5 | -13.5 | -8.9 | 10/0/0 |
| Attn scratch | Fog+Mask | +19.5 | -11.1 | -4.2 | +1.4 | 30/0/4 |
| Attn curriculum | Fog+Mask | +18.1 | +20.6 | +19.1 | +19.3 | 30/30/30 |

# Methods fact sheet (checked 2026-11-17)

Every fact gives its source: `file:line` in this repository, a data file and how the number was computed, or
a command run on the training host (`ssh computing`, `~/projects/ppo_atari`, same code at commit `cb297ec`).
"Step" always means one **agent step** (one action = 4 emulator frames). Agents: `cnn` = CNN, `lstm` = LSTM,
`attn_lstm_wide` = Attn. Views: `clean`, `mask`, `fog`, `fog_mask` = Clean, Mask, Fog, Fog+Mask.

## 1. Environment and preprocessing

| fact | value | source |
|---|---|---|
| Environment | Gymnasium `ALE/Pong-v5`, built with `frameskip=1`, `repeat_action_probability=0.0` (no sticky actions; overrides v5's default 0.25) | `src/pong_rl/train.py:88`, `src/pong_rl/envs.py:18-33` |
| Software (evaluation rows) | Python 3.13.18, torch 2.15.0+cu132, gymnasium 1.4.0, ale-py 0.12.1, numpy 2.5.4 | `software_versions` field of every row of `evaluations/sweep_stochastic.jsonl` |
| Preprocessing | `gym.wrappers.AtariPreprocessing(noop_max=30, frame_skip=4, screen_size=84, terminal_on_life_loss=False, grayscale_obs=True)`: action repeated 4 frames, max-pool of the last two frames, ALE grayscale, `cv2.resize` to 84x84 with `INTER_AREA`, 1-30 random no-ops at reset; pixels kept as uint8 0-255 (`scale_obs` default False) | `src/pong_rl/envs.py:34-41`; gymnasium `atari_preprocessing.py` lines 215-244 |
| Frame stack | `FrameStackObservation(stack_size=4)` for cnn, `1` for lstm and attn_lstm_wide (channel dim kept: (1,84,84)) | `src/pong_rl/train.py:34`, `src/pong_rl/envs.py:48-49` |
| Input scaling | observation / 255 inside each model | `src/pong_rl/models.py:89, 165, 240` |
| Action set | Discrete(6), minimal set: NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE | checked with `env.unwrapped.get_action_meanings()` (ale-py 0.12.1) |
| Reward | raw game reward, +1 / -1 per point, no clipping wrapper | `src/pong_rl/envs.py:20-50` (no reward wrapper); `src/pong_rl/rollouts.py:98` |
| Episode | one full game (first to 21 points, ALE terminal); truncation at `max_num_frames_per_episode = 108000` frames = 27,000 agent steps | `max_num_frames_per_episode` field of the evaluation rows; ALE v5 spec |
| Points are not episode ends for GAE | only the game end (zero bootstrap) or a truncation / rollout end (bootstrapped) cuts the return | `src/pong_rl/rollouts.py:41-51, 99-100, 112-122` |
| Training budget | 15,000,000 agent steps summed over 16 games (= 60M emulator frames); the last batch overshoots: every final model is at 15,003,648 steps, 3,663 PPO updates (scratch) | `src/pong_rl/train.py:92`, `src/pong_rl/rollouts.py:93`; `training_global_step`, `training_updates` in `evaluations/sweep_stochastic.jsonl` |

## 2. Views (occlusion)

Geometry of the 84x84 frame (`src/pong_rl/wrappers.py:4-18`): background value 87; court rows y in [14, 77);
the top-wall edge row 13 has clean value 176 and the bottom-wall edge row 77 has 147; opponent (CPU) paddle at
x 8-10, agent paddle at x 73-75; midline x = 42.

- **How.** `CourtColumnMaskWrapper` sets, in columns [x_start, x_end), rows 14-76 to 87 and restores rows 13
  and 77 to 176 and 147 (the resize blends objects touching a wall into the edge rows, which would otherwise
  leak their position) (`src/pong_rl/wrappers.py:34-48`).
- **Stage.** Applied to every preprocessed 84x84 grayscale frame, after `AtariPreprocessing` and before frame
  stacking, so each of the CNN's 4 stacked frames is occluded (`src/pong_rl/envs.py:42-49`).
- **Fog** (`--use-fog`): columns x in [42, 72), i.e. x = 42-71, 30 of 84 columns: the agent's half up to,
  not including, its paddle (x >= 72 stays visible) (`src/pong_rl/wrappers.py:51-56`).
- **Mask** (`--mask-enemy`): columns x in [6, 12), i.e. x = 6-11, which hides the opponent paddle (x 8-10)
  entirely (`src/pong_rl/wrappers.py:59-63`).
- **Fog+Mask**: both wrappers, fog first (`src/pong_rl/envs.py:44-47`). **Clean**: none.
- Not occluded in any view: the score digits (rows 0-12, above the top wall), both walls, the agent's paddle.
- **Reading object positions for analysis.** `CleanFrameTap` keeps the unoccluded frame (inserted before the
  occlusion wrappers, `src/pong_rl/wrappers.py:21-31`, `src/pong_rl/envs.py:42-43`). On it, a pixel is an
  object pixel if |value - 87| > 20 inside the court rows; ball = mean position of object pixels in columns
  12-72, opponent paddle = columns 8-10, agent paddle = columns 73-75 (centre = mean row). The ball counts as
  visible to the agent if any ball pixel survives on the occluded frame (`src/pong_rl/analysis/scene.py:11-50`;
  same rule in `scripts/fog_exposure.py:48-74`). A ball touching a paddle can be missed for a step.

## 3. Architectures (verified by instantiating the models with 6 actions)

Shared Nature-DQN convolutions (`src/pong_rl/models.py:43-52`): Conv(in, 32, 8x8, stride 4) - ReLU -
Conv(32, 64, 4x4, stride 2) - ReLU - Conv(64, 64, 3x3, stride 1) - ReLU, giving a 7x7x64 map for an 84x84
input. No pooling, no batch/layer normalisation in any CNN or LSTM agent. Initialisation: orthogonal, gain
sqrt(2), zero bias (`models.py:36-40`); actor head gain 0.01, critic head gain 1 (`models.py:84-85, 157-158,
230-231`); LSTM weights orthogonal gain 1, biases 0 (`models.py:68-73`). Heads: actor = Linear to 6 logits
(categorical policy), critic = Linear to 1.

| agent | pipeline | parameters |
|---|---|---|
| CNN (`Agent`, `models.py:76-102`) | 4x84x84 -> convs -> flatten 3136 -> Linear 3136->512 + ReLU -> actor (512->6), critic (512->1) | **1,687,719** (convs+FC 1,684,128; actor 3,078; critic 513) |
| LSTM (`LSTMAgent`, `models.py:144-179`) | 1x84x84 -> convs -> flatten 3136 -> Linear 3136->512 + ReLU -> LSTM(512->128), 1 layer -> actor (128->6), critic (128->1) | **2,007,591** (convs+FC 1,677,984; LSTM 328,704; actor 774; critic 129) |
| Attn (`WideAttentionLSTMAgent`, `models.py:280-291`, base `AttentionLSTMAgent` `models.py:182-277`) | 1x84x84 -> convs -> 49 cells x 64 features, + 2 fixed coordinate channels (x, y in linspace(-1, 1, 7), not learned) -> 66-d cells; per head h = 1..8: keys Linear(66 -> 8x64), values Linear(66 -> 8x320) + ReLU, query Linear(128 -> 8x64) from the LSTM state h_{t-1}; keys and queries layer-normalised per head **without learned scale/shift** (`F.layer_norm`); scores q.k / sqrt(64), softmax over the 49 cells per head; readout = concatenated weighted value sums, 8x320 = 2560 -> Linear 2560->512 + ReLU -> LSTM(512->128) -> actor, critic | **1,984,551** (convs 71,840; keys 34,304; values 171,520; query 66,048; readout FC 1,311,232; LSTM 328,704; actor 774; critic 129) |

- Attn: the readout (through the 512 ReLU layer) is the LSTM's only input; there is no skip path from the
  conv map or the frame to the LSTM (`models.py:266-267`). The query uses the state at the start of the step
  (h_{t-1}), so attention runs inside the time loop (`models.py:257-267`).
- Attn constants: 8 heads, key size 64, value size 320, readout layer 512 (`models.py:18-21`); its parameter
  count is 1.1% below the LSTM's (1,984,551 vs 2,007,591), as the code comment intends (`models.py:15-17`).
- Attention weights are returned per head, cells in row-major order (row = y), for analysis (`models.py:199-201`).
- Memory: LSTM hidden size 128 for both recurrent agents (`models.py:10`); (h, c) zeroed at every game start
  (`rollouts.py:106-108`; evaluation `evaluate.py:114`).
- Parameter counts: `sum(p.numel())` after `make_agent(arch, env)` with a (k, 84, 84) observation space and
  Discrete(6); the same code is in `scripts/paper_figures/fig_agents.py` (`parameters()`).

## 4. PPO

All values are both the code defaults and what is stored in every final checkpoint of the 63 models (`args`
of each `final.pt`, read on the host: identical for all, except `replay_checkpoint_threshold`, 2048 for cnn
and lstm, 0 for attn_lstm_wide, which only changes memory use: `scripts/run_wide.sh:19-23`).

| hyperparameter | value | source |
|---|---|---|
| parallel games | 16 (in one process, `SyncVectorEnv`, autoreset disabled) | `train.py:94, 396-410` |
| rollout length | 256 steps per game -> 4,096 steps per update | `train.py:95`, `rollouts.py:54-61` |
| epochs / minibatches | 4 epochs x 4 minibatches = 16 optimizer steps per update | `train.py:99-100`, `ppo.py:87-154` |
| optimiser | Adam, lr 1e-3 (all agents), eps 1e-5 | `train.py:38, 429` |
| lr schedule | linear decay to 0 over the run's own steps: lr x (1 - (step - start)/(total - start)) | `train.py:465-468` |
| discount, GAE | gamma 0.99, lambda 0.95 | `train.py:97-98` |
| clip | ratio clip 0.1; value loss clipped with the same 0.1 around the old value | `train.py:102-103`, `ppo.py:129-134` |
| loss | L = L_clip - 0.02 x entropy + 0.5 x L_value, L_value = 0.5 x max(squared errors) | `train.py:104-105`, `ppo.py:134, 140` |
| advantage normalisation | over the whole 4,096-step batch | `ppo.py:70-72` |
| grad clip | global norm 0.5 | `train.py:106`, `ppo.py:152` |
| target KL | none | `train.py:107` |
| determinism | `cudnn.deterministic = True`, seeds = training seed (1, 2, 3) | `train.py:74, 378-383` |

**Recurrent sequences.** Each rollout is cut into sequences at game ends only (a game ending mid-rollout is
reset at once, its memory zeroed). Each sequence stores the (h, c) it started from (carried over from the
previous rollout, detached; zero after a reset) and is replayed from it during the update, with full
backpropagation through time over the whole sequence (up to 256 steps; gradient checkpointing in 32-step
chunks is exact, no truncation) (`rollouts.py:54-133`, `ppo.py:12-60`). Minibatches keep sequences whole and
are balanced by step count (greedy assignment, longest first), weighting the loss by transitions
(`ppo.py:89-101, 139-141`). CNN minibatches are random permutations of single steps (`ppo.py:102-104`).

**Scratch runs.** 15M steps from random weights on one view, 3 seeds (`run_all.sh:21-25, 79-89` for cnn/lstm;
`scripts/run_wide.sh:24-29, 78-85` for attn_lstm_wide).

**Curriculum ("clean_10.0M_to_<view>") runs.** Start from the same-seed clean scratch run's `step_10.0M.pt`
(saved at 10,002,432 steps), train on the target view to 15M (5,001,216 steps, 1,221 updates), fresh Adam,
learning rate restarted at 1e-3 and annealed to 0 over the fine-tune (`run_all.sh:91-108`,
`scripts/run_wide.sh:87-106`, `train.py:243-267, 336-339, 429, 465-468`; `init_from` and `training_updates`
in the evaluation rows). Note the parent's own schedule had reached lr ~3.3e-4 at 10M.

**Resumed runs (power cuts).** Among the 63 final models, 7 attn_lstm_wide runs were resumed: scratch fog_mask
seed 2 from its 1.0M milestone (Adam state restored), and the curriculum fog and mask runs (seeds 1-3) from
their starting 10.0M checkpoint (i.e. restarted). A resumed process draws new game/action seeds
(`train.py:379`). Source: `resumed_from` field of each `final.pt` (host).

## 5. Evaluation protocol

`scripts/evaluate_sweep.py` -> `src/pong_rl/evaluate.py:91-170`; rows in `evaluations/sweep_stochastic.jsonl`.

- Every final model is played on all 4 views, 30 games per (model, view); 63 models x 4 views = 252 rows
  (`checkpoint_file == "final.pt"`, agents cnn/lstm/attn_lstm_wide; no duplicate rows, one sha256 per run).
- Game k uses env seed 10000 + k (k = 0..29) (`evaluate_sweep.py:240-241`, `evaluate.py:109-111`); the
  start differs only by the 1-30 reset no-ops, as sticky actions are off (`evaluate_sweep.py:28-31`).
- Stochastic policy: actions sampled from the softmax of the actor logits with a CPU `torch.Generator`
  seeded with the env seed per game (`evaluate.py:113, 124-127`); CPU, model in `eval()`; memory zeroed at
  each game start (`evaluate.py:114`). Protocol in every row: `{"episodes": 30, "seed": 10000,
  "policy": "stochastic", "device": "cpu"}`.
- Score = mean return over the 30 games (`metrics.py:49`); no game in these 252 rows hit the frame cap
  (`summary.timeouts == 0` in all rows).

## 6. Fog exposure (how long the fog hides the ball)

Source: `evaluations/fog_exposure.jsonl`, written by `scripts/fog_exposure.py`: the 12 scratch fog and
fog_mask models of **cnn and lstm only** (seeds 1-3; the file has no attn_lstm_wide rows), each playing the
evaluation's 30 games (seeds 10000-10029, stochastic) on its own view = 360 games. A hidden run is a maximal
stretch of consecutive steps with the ball on the court but not on the agent's frame; "incoming" = the ball
moving towards the agent when it enters (`fog_exposure.py:77-91`).

- **Incoming hidden runs: median 14 steps, IQR 13-14** (n = 7,885 runs; mean 13.58, range 3-14). Computed by
  pooling `games[].runs[]` with `direction == "incoming"` over all 12 rows (numpy percentiles 25/50/75).
  Same median and IQR 13-14 for cnn and lstm separately; fog alone: IQR 14-14; fog_mask: 13-14. 99.4% of
  incoming runs end with the ball re-emerging at the agent's side (7,840 `emerged`, 45 `vanished`).
- **Stack-blind share: 73.9% of all hidden steps** (131,310 / 177,702): steps at which none of the last 4
  frames (the CNN's stack) showed the ball (sum of `games[].stack_blind` / sum of `summary.hidden_steps`,
  `fog_exposure.py:94-102, 128-137`). **Restricted to incoming flights: 77.9%** (83,422 / 107,077; recomputed
  from `games[].trace.visible` with the same 4-step window over the steps of each incoming run). Outgoing:
  63.1%.
- Hidden steps are 35-45% of steps with the ball on court (`summary.hidden_fraction`, per model).

## 7. Models

From `evaluations/sweep_stochastic.jsonl` rows with `checkpoint_file == "final.pt"` and arch in {cnn, lstm,
attn_lstm_wide}: **63 models**.

- Scratch: 3 agents x 4 views x 3 seeds = 36 (all present).
- Curriculum (clean 10M -> view, 5M on the view): 3 agents x {mask, fog, fog_mask} x 3 seeds = **27, for all
  three agents** (the clean scratch runs are their parents).
- Not in the 63 (evaluated in `evaluations/controls_stochastic.jsonl`): E6 fine-tune controls on fog_mask,
  3 seeds each: `cnn __ft15M`, `lstm __ft15M` (15M-step fine-tunes), `lstm __reinit_core`.

## 8. Compute

- Host hardware (`nvidia-smi`, `lscpu`, `free -g` on the host): 1x NVIDIA GeForce RTX 3070 (8 GB), Intel Core
  i5-13600KF (14 cores / 20 threads, up to 5.1 GHz), 30 GB RAM. Training uses 1 torch CPU thread per run
  (`train.py:310`), several runs at once (default at most 8 in `run_all.sh:24`, 6 in `scripts/run_wide.sh:26`).
- Wall-clock per run = sum over a run's processes of the last `wall_s` in `logs/<run>/updates_*.jsonl`
  (host), i.e. with other runs sharing the machine; median (min-max):

| | CNN | LSTM | Attn |
|---|---|---|---|
| scratch, 15M steps (12 runs each) | 4.0 h (3.9-4.2) | 4.1 h (3.9-4.4) | 15.0 h (14.0-15.4) |
| curriculum, 5M steps (9 runs each) | 1.35 h (1.32-1.38) | 1.38 h (1.34-1.45) | 5.6 h (2.7-5.8) |

  Total over the 63 runs: about 347 run-hours (48 + 49 + 180 scratch, 12 + 13 + 45 curriculum). The Attn
  agent is about 3.7x slower than the LSTM (its attention runs step by step inside the time loop).

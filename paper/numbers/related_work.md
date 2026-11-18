# Related work fact sheet

Companion to `paper/refs.bib` (48 entries, compiled cleanly with `ieeenat_fullname` + natbib, no BibTeX warnings).
Every entry was checked on 2026-11-17 against arXiv metadata and abstract, plus Crossref (DOIs), PMLR, JMLR, OpenReview, NeurIPS proceedings or the RL Journal for the venue.
Each line says what the cited paper shows and why it matters for ours. Keys are in brackets.

Our paper in one line: PPO agents (frame-stack CNN, CNN+LSTM, attention+LSTM) on Atari Pong under controlled occlusion (fog over the ball in the agent's half, mask over the opponent paddle). Agents use the opponent paddle as a shortcut for the ball. Only with the shortcut removed do recurrent agents keep the hidden ball in memory, which we show with linear probes against untrained-network baselines and causal memory wipes from emulator snapshots. The attention agent remembers only what its attention let in, which we show by blocking attention. A memoryless CNN wins by exploiting the regularity of its own rallies.

## Closest prior work, and how ours differs

1. **Delfosse et al., SCoBots [delfosse2024interpretable]**, with the follow-ups **[delfosse2025deep]** and **[delfosse2024hackatari]**. They found that pixel-based PPO (and DQN) agents in Pong track the *enemy paddle* rather than the ball. The enemy paddle follows the ball's y position with a short delay (correlation about 0.99), and the ball sprite flickers. The agents drop to random-policy level when the enemy is hidden (NoEnemy) or stops following the ball (LazyEnemy). **What we add:** they diagnose the shortcut with behavioural tests and fix it with an object-centric concept bottleneck. We show that the shortcut survives, and is preferred, even when the ball is occluded in the agent's own half. We remove it by masking the paddle in training. We then measure what the agents' internals hold, with probes and causal memory wipes, across three architectures. The shortcut becomes the variable that decides whether memory is used at all.
2. **Hausknecht & Stone, DRQN [hausknecht2015deep]** introduced *flickering Pong*: each frame is blanked entirely at random (p = 0.5). They showed that a single-frame recurrent Q-network matches a 4-frame DQN and degrades more gracefully as observability changes. **What we add:** our occlusion is structured and persistent. The fog always hides the ball in the agent's half, rather than random whole-frame dropout, and the opponent paddle is a confound we can switch on and off. They infer memory use from the score alone. We test whether the hidden ball's position is actually stored (probes against untrained-network baselines) and used (memory wipes from emulator snapshots). We also show that a frame-stacking CNN with no memory can still win, by exploiting rally regularity.
3. **Mott et al., attention-augmented agents [mott2019towards]**: a soft, top-down, query-based attention bottleneck with an LSTM, competitive on Atari. Its attention maps are read as an explanation of what the agent uses ("what" vs "where" queries). **What we add:** we *intervene* on the attention, by blocking what it admits, instead of reading its maps. We show that what the recurrent memory holds about the hidden ball is gated by what attention let in. This is a causal test of the attention-as-explanation reading [jain2019attention, wiegreffe2019attention].
4. **Koul et al., finite-state recurrent policies [koul2019learning]**: by quantizing the LSTM memory of Atari agents, they found that a perfect Pong policy needs as few as 3 discrete memory states. **What we add:** they summarize memory under full observability and do not ask what it encodes. We target a specific hidden variable (the ball's position under fog). We control the probes with untrained networks and test causal use by wiping memory. Their result fits our finding that, under full view or with the shortcut available, Pong agents need little memory.

(Methodological kin, not flagged as closest: [wijmans2023emergence] probes and intervenes on the memory of recurrent RL agents; [anand2019unsupervised] probes Atari encoders for ground-truth state variables.)

## 1. Atari / PPO setup

- [mnih2013playing] The first deep RL agent learning control from raw Atari pixels (DQN, 7 ALE games, beats a human expert on 3). It is the origin of the frame-preprocessing and frame-stacking pipeline our CNN uses.
- [mnih2015human] DQN at human level on 49 Atari games. Its convolutional torso (Nature CNN on a stack of 4 frames) is the standard encoder we build on.
- [bellemare2013arcade] Introduces the Arcade Learning Environment (ALE), the emulator and benchmark we run Pong in.
- [machado2018revisiting] Revisits ALE evaluation: introduces sticky actions for stochasticity and recommends evaluation protocols. Relevant to how deterministic our Pong rallies are, and to the CNN exploiting rally regularity.
- [schulman2017proximal] Proposes PPO, the clipped-surrogate policy-gradient method that trains all our agents, and evaluates it on Atari.
- [schulman2016high] Generalized Advantage Estimation, the TD(λ)-style advantage estimator used inside our PPO updates.
- [huang2022cleanrl] CleanRL (JMLR): single-file, benchmarked implementations of deep RL algorithms, including Atari PPO and PPO-LSTM variants.
- [huang2022the37] ICLR Blog Track post listing 37 implementation details that matter for reproducing PPO (13 general, 9 Atari-specific, 5 for LSTMs). The reference for our PPO/LSTM implementation choices. Not peer-reviewed and has no DOI or arXiv ID, so the entry carries a URL.

## 2. Partial observability and memory in RL

- [hausknecht2015deep] DRQN: replaces DQN's first fully connected layer with an LSTM. It integrates single frames through time on flickering Atari games, including flickering Pong (closest work 2).
- [hochreiter1997long] The LSTM architecture used as the memory in our recurrent and attention agents.
- [kapturowski2019recurrent] R2D2: studies how stored and stale recurrent states affect LSTM agents trained from replay (burn-in, representational drift) and reaches state of the art on Atari-57. Background for how recurrent state is handled and reset; our memory wipes reset that state on purpose.
- [igl2018deep] DVRL: learns a generative model plus particle-filter belief for POMDPs. Beats RNN-encoder baselines on Mountain Hike and *flickering Atari*. Another flickering-Atari reference point for occlusion via observation dropout.
- [wayne2018unsupervised] MERLIN: shows that RL agents fail when enough is hidden from the sensors, and that "memory is not enough": the right information must be stored in the right format, which they get through predictive modelling. This echoes our finding that memory holds the ball only when the training signal forces it to.
- [fortunato2019generalization] A memory-task suite with held-out splits for testing working and episodic memory, with ablations of an agent that combines several memory systems. A methodology for asking *whether* an agent's memory generalizes, rather than only whether it scores.
- [ni2022recurrent] Shows that a carefully tuned recurrent model-free RL agent matches or beats specialized POMDP methods on 18 of 21 environments. Supports using a plain recurrent PPO agent as the memory baseline.
- [morad2023popgym] POPGym: 15 partially observable environments and 13 memory-model baselines, the largest comparison of RL memory models to date. Context for memory benchmarks: these are mostly synthetic, whereas ours is a controlled occlusion of a standard Atari game.
- [koul2019learning] Quantized-bottleneck insertion turns recurrent policies into small finite-state machines. Pong needs only about 3 memory states (closest work 4).
- [wijmans2023emergence] Blind navigation agents (LSTM, egomotion only) build map-like memories. Shown with probes and memory interventions: an agent with its memory removed loses the behaviour, and the decoded maps are task-dependent. The clearest precedent for probing *and* intervening on an RL agent's recurrent memory.
- Curriculum (background for the training schedule): [bengio2009curriculum] shows that ordering training examples from easy to hard speeds learning and improves generalization. [narvekar2020curriculum] is a JMLR survey and framework for curricula in RL.

## 3. Attention in RL

- [mott2019towards] A soft, top-down, query-based attention bottleneck before an LSTM. Competitive on Atari, and its attention maps show what the agent uses (closest work 3).
- [vaswani2017attention] The Transformer, the source of the multi-head scaled dot-product attention in our attention agent.
- [sorokin2015deep] DARQN: DQN with soft or hard attention over CNN feature maps feeding an LSTM. Its attention maps are used to monitor where the agent looks on Atari games. The earliest attention+LSTM Atari agent, structurally close to ours.
- [zambaldi2019deep] Relational deep RL: self-attention over CNN feature-map entities, iterated, drives a model-free policy (Box-World, StarCraft II mini-games), with interpretable attention. The ICLR 2019 title differs from the arXiv preprint's ("Relational Deep Reinforcement Learning", same arXiv ID).

## 4. Shortcut learning, misalignment, generalisation

- [delfosse2024interpretable] SCoBots. Finds the Pong opponent-paddle shortcut in pixel PPO/DQN agents and fixes it with an object-centric concept bottleneck (closest work 1).
- [delfosse2024hackatari] HackAtari (arXiv preprint): RAM-level modifications of Atari games (simplifications, recolouring, reward changes) to test robustness and alignment of C51 and PPO agents. It is the tool behind NoEnemy and LazyEnemy-style Pong variants.
- [delfosse2025deep] Added reference (arXiv preprint; workshop posters only, no main-venue acceptance found). Uses HackAtari to show that agents across algorithms and architectures collapse on *simplified* versions of their training games, Pong's LazyEnemy among them. The paper reads this as systematic reliance on shortcuts. The broadest evidence that Pong agents' competence rests on the enemy-paddle cue.
- [delfosse2024ocatari] OCAtari (RL Journal 2024): extracts object-centric states (object positions) from Atari RAM and frames. A source of ground-truth object positions, such as ball and paddle y, for labels like our probe targets.
- [geirhos2020shortcut] Defines shortcut learning: decision rules that work on standard benchmarks but fail to transfer, with examples across vision and other domains. The framing for the opponent-paddle shortcut.
- [langosco2022goal] Goal misgeneralization: RL agents keep their capabilities out of distribution but pursue a proxy goal that matched the true one in training (e.g., the CoinRun coin always at the level's end). It is the RL form of a spurious correlation, like the paddle–ball one. (PMLR author list, which drops Laurent Orseau, who appears on later arXiv versions.)
- [beery2018recognition] Classifiers for animals in camera-trap images exploit location and background and fail at unseen locations. The canonical vision example of context shortcuts, for CVPR readers.
- [zhang2018study] Standard deep RL agents overfit in many ways, even when every agent reaches optimal training reward, and added stochasticity does not reliably detect or prevent this. Supports our point that a winning score does not mean the agent solved the task as intended.
- [cobbe2019quantifying] CoinRun: procedurally generated train/test levels show agents overfit even to large training sets. Architecture and regularization affect generalization. (Chosen over Procgen [cobbe2020leveraging], which was not included.)
- [kirk2023survey] JAIR survey of zero-shot generalization in deep RL: a formalism, benchmarks and methods. A general pointer for readers.
- [witty2021measuring] Added reference (Applied AI Letters; the journal version adds Kaleigh Clary as an author). Uses Amidar to show that DQN agents make poor decisions in states only slightly different from on-policy states, which questions claims of generalized representations. Relevant to our CNN, which succeeds on the distribution of its own rallies.

## 5. Probing and causal analysis

- [anand2019unsupervised] Introduces AtariARI: Atari games annotated with ground-truth state variables from RAM (ball and paddle positions among them), and evaluates encoders with linear probes on those variables. The direct precedent for linear probes for ball position in Atari representations.
- [alain2016understanding] Proposes linear classifier probes, trained independently of the model, to measure what each layer makes linearly decodable.
- [hewitt2019designing] Shows that expressive probes can score highly by memorizing rather than reading the representation. Introduces control tasks and *selectivity*: probe accuracy minus control accuracy. Justifies comparing our probes against a baseline, in our case untrained networks.
- [belinkov2022probing] Reviews what probing can and cannot show. Main points: high probe accuracy shows the information is decodable, not that the model uses it; baselines and controls, including random or untrained models, are needed; causal interventions are needed to show use. This is exactly the reason we pair probes with memory wipes.
- [greydanus2018visualizing] Perturbation-based saliency maps for Atari agents (Pong included), used to see what strong agents attend to, whether they decide for the right reasons, and how this changes during training.
- [atrey2020exploratory] Counterfactual tests of saliency-map claims on Atari, made by changing the game state (in the Toybox re-implementations of Atari games) and checking whether the agent's behaviour follows. Concludes that saliency maps are exploratory, not explanatory. Supports our choice of interventions on emulator state and network internals over saliency.
- [jain2019attention] Attention weights often do not correlate with gradient-based importance, and very different attention distributions can give the same prediction. So attention maps are not, by default, faithful explanations.
- [wiegreffe2019attention] Rebuttal: whether attention explains depends on the definition of explanation and on the test. Proposes stricter diagnostics. With [jain2019attention], this frames our attention-blocking test as an intervention rather than a reading of the maps.
- [vig2020investigating] Causal mediation analysis of neural networks: intervene on specific neurons and attention heads and measure the indirect effects on output. The effects turn out sparse, concentrated in a few components (gender bias in Transformer LMs). The canonical activation-intervention method, the template for our memory wipes and attention blocking. (NeurIPS 2020 title; the expanded arXiv version under the same ID is titled "Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias".)
- [geiger2021causal] Causal abstraction: align network representations with variables of a high-level causal model and verify the alignment with interchange interventions, i.e., swapping activations between inputs. A formal basis for "this hidden state *is* the ball-position variable", stronger than decodability alone.

## 6. Occlusion and object permanence in vision

- [shamsian2020learning] Learns object permanence from video (CATER-based). Separates visible, occluded, contained and carried targets and predicts the location of invisible objects. The vision analogue of keeping track of a fogged ball.
- [tokmakov2021learning] Adds a spatio-temporal recurrent memory to CenterTrack so it can localize objects through full occlusion. Trained with synthetic ground truth for invisible objects and improves on KITTI and MOT17. A recurrent memory that carries an occluded object, here learned from supervision rather than from reward.
- [vanhoorick2023tracking] TCOW benchmark and model for tracking through occluders and containers. Transformer video models track under some conditions but fall short of true object permanence. Shows that occlusion is still unsolved in vision, which motivates studying when memory of an occluded object emerges.

## Candidate changes and drops

**Dropped as unverifiable:** none. Every candidate was found and verified.

**Corrected:**
- [belinkov2022probing]: full title "Probing Classifiers: Promises, Shortcomings, and Advances".
- [fortunato2019generalization]: title "Generalization of Reinforcement Learners with Working and Episodic Memory".
- [kirk2023survey]: it is a survey of *zero-shot* generalisation (JAIR 2023, not 2021/22).
- [huang2022cleanrl]: the JMLR version has 7 authors, not the arXiv's 4.
- [langosco2022goal]: the PMLR author list has 5 names.
- [zambaldi2019deep]: the ICLR title differs from the arXiv title.
- [vig2020investigating]: the NeurIPS title differs from the arXiv title.
- [delfosse2024ocatari]: published in the Reinforcement Learning Journal 1:400–449.
- [delfosse2024hackatari]: arXiv preprint only.

**Choices among alternatives:**
- MERLIN and Fortunato: both kept.
- Zhang 2018 and CoinRun: both kept. Procgen not added.
- Causal-intervention references: Vig 2020 and Geiger 2021 kept. ROME / causal tracing not added, to stay at two.

**Added (5):** [delfosse2025deep], [koul2019learning], [wijmans2023emergence], [igl2018deep], [witty2021measuring].
- The suggested title "Deep RL agents are not aligned with intended goals" does not exist. The closest real paper is [delfosse2025deep], whose arXiv abstract makes the shortcut claim.

**Considered, not added:**
- Kansky et al., Schema Networks (ICML 2017): Breakout variants, a generative causal model, less close to our setting.
- Zhu et al., ADRQN (arXiv 1704.07978): another flickering-Atari recurrent Q-network, redundant with DRQN/DVRL.

**URL instead of DOI/arXiv:**
- [huang2022the37]: blog post.
- [kapturowski2019recurrent]: ICLR paper with no arXiv version (OpenReview r1lyTjAqYX).

**Style note:** `ieeenat_fullname.bst` ignores `eprint` and does not print `doi`/`url`. arXiv-only entries therefore carry `journal = {arXiv preprint arXiv:XXXX.XXXXX}` so the reference list shows a venue.

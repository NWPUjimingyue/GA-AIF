# GA-AIF: active inference against generative masquerade attacks on UAV navigation

Code of the manuscript

> M. Ji, L. Lin, X. Zhang and Q. Pan, "Active Inference against Generative Masquerade Attacks on UAV Navigation," submitted to *IEEE Transactions on Cybernetics*.

The repository contains the closed-loop simulator, the method, every comparator, the experiment pipeline and the plotting scripts. Every simulation figure and every table of the manuscript and its supplementary material is produced by the scripts listed in [Reproducing the paper](#reproducing-the-paper). Everything runs on a CPU, and nothing is mocked.

## Problem and method

An onboard assessor of a UAV must attribute the mechanism of a threat, not only detect it, because a gust calls for disturbance rejection whereas a spoofed position fix calls for a navigation fallback. A spoofer that pulls the vehicle slowly produces the navigation residual of benign multipath drift, and a generative attacker can reshape spoofing until a passive learner calls it drift. GA-AIF (generative adversarial active inference) acts on the evidence instead.

* **Generative model.** A 31-state hidden Markov model of domain, mechanism and severity grade. The passive likelihood is learned by an AC-VAEGAN from scarce records, and the belief update minimizes the variational free energy (Lemma 1).
* **Masquerade attacker.** A generator reshapes spoofing until it looks like drift. Its value bounds every passive assessor (Lemma S1 of the supplement), and the same generator supplies red team records.
* **Belief reasoning.** Contextual discounting and Dempster's rule keep spoofing plausible where validation records show that the passive belief is unreliable (Lemma 2).
* **Private probes.** The outcome of a navigation probe is the generalized likelihood ratio of the whitened filter innovations over 22 candidate spoofers. Expected free energy issues a probe only when its information exceeds its cost.

## Theoretical results

| Result | Statement | Code |
|---|---|---|
| Lemma 3 | Bhattacharyya separation of a probe against a spoofer that compensates its delay, closed form for a sine, Eqs. (19) to (23) | `method/theory.py`, `experiments/s35_probe_theory.py` |
| Theorem 1 | Lower bound on the expected separation of a random probe against every spoofer with delay tau, attained by the cancelling spoofer, which removes every part of the whitened innovation that the samples known by t - tau determine; a deterministic probe keeps a separation bounded uniformly in its duration, Eqs. (24) to (28) | `experiments/s35_probe_theory.py` (`optimal_columns`, `optimal_separation`), `experiments/s44_glr_theory.py`, `tests/test_error_bound.py` |
| Theorem 2 | Attribution error of a probe: every deterministic probe keeps an error floor against the cancelling spoofer, whereas the mean error of a Gaussian random probe falls below a determinant for linear spoofers and, for every spoofer with delay tau, linear or not, below a product over holds at least tau apart, with the explicit rate of Eq. (32) that sets the hold length, Eqs. (29) to (32) | `experiments/s35_probe_theory.py` (`error`, `single_hold_gain`), `tests/test_error_bound.py` |
| Lemma 4 | False alarm and miss bounds of the generalized likelihood ratio, also for a spoofer outside the candidate set (mismatch Delta), and the mean miss probability under a random probe with a fixed threshold, Eqs. (33) and (34) | `method/matched.py`, `experiments/s44_glr_theory.py` (`mismatch_bound`, part `ext`), `tests/test_round3.py`, `tests/test_error_bound.py` |
| Theorem 3 | Two-sided bound of the information gain of a probe, an entropy threshold for probing, the threshold rule under a masquerade and the design inequality of the reliability cap, the visible fraction and the probe cost, Eqs. (35) to (38) | `method/assessor.py` (`EFEPolicy`), `figures/fig_efe.py` |
| Lemmas S1, S2 | Passive limit of every decision rule; separation of at most the order of tau^(2r) that any bounded probe adds against the anticipating spoofer | `experiments/s05_passive_ceiling.py`, `tests/test_theory.py`; `tests/test_revision.py` |

Earlier analyses of dynamic watermarking and of spoofing detection by maneuvers assume that the attacker cannot observe the realization of the excitation in time. Theorems 1 and 2 cover every spoofer that observes the response of the vehicle after a delay, including the cancelling spoofer that predicts every deterministic probe and removes the filter memory of the residuals it knows, and in the closed loop the sine probe recognizes at most 3% of its reshaped spoofing, whereas the random probe recognizes 41% to 55% and every passive method at most 15% in calm air (Fig. 2).

## Quick start

```sh
pip install -r requirements.txt            # Python 3.11 or later, CPU only
python -m pytest -q tests                  # 553 checks in about 10 s (theory, simulator, assessor, data provenance)
python -m scripts.demo                     # about 30 s with the shipped assets in assets/
python -m scripts.data_sources             # origin and seeds of every data file, checksums of the assets
```

The demo flies one episode of every mechanism and eight episodes of spoofing reshaped by the trained attacker, each batch once passively and once with expected free energy probing, with shared random numbers. It prints the attributed mechanisms and saves `figures/preview/demo_beliefs.png`. Eight episodes are too few to show the gain of probing, which the pipeline measures on 48 episodes per set and five seeds.

The probe theory runs in a few minutes without any other step:

```sh
python -m experiments.s35_probe_theory          # rev/theory.pkl: separation of Lemma 3 and Theorem 1 (Fig. 4(a)), about 1 min
python -m experiments.s35_probe_theory design   # rev/design.pkl: probe design and rate of Eq. (32) (Section S5-C), about 2 min
python -m experiments.s35_probe_theory offset   # rev/offset.pkl: holds offset from the frames (Section S1-E), about 2 min
python -m experiments.s35_probe_theory error    # rev/error.pkl: attribution error of Theorem 2 (Fig. 4(b)), about 3 min
python -m experiments.s44_glr_theory            # rev/theory3.pkl: generalized likelihood ratio (Fig. 4(a), (c)), about 8 min
python -m experiments.s44_glr_theory ext        # rev/theory3x.pkl: candidate set with the cancelling spoofer (Fig. 4(c)), about 8 min
python -m experiments.s44_glr_theory law        # rev/outlaw3.pkl: outcome law of spoofing, Eq. (8), about 5 min
python -m figures.fig_design                    # probe design figure from rev/design.pkl (values quoted in Section S5-C)
```

The outcome-law step prints the visible fractions 0.44 (sine) and 0.62 (random probe) used in the paper, and the offset step prints the separation quoted in the remark after Theorem 1.

## Repository layout

```
config.py              paths (results directory set by GAAIF_RESULTS, default ./results)
sim/                   closed-loop simulator (100 Hz physics, 10 Hz evidence)
  core.py                quadrotor, navigation Kalman filter, GNSS with spoofer and jammer, link, radar,
                         avoidance, turbulence with gusts, the 26 evidence channels and the probe outcome
  missions.py            four mission families and obstacle layouts
  vision.py              camera renderer from geometry, learned obstacle detector with an implanted backdoor
  attacks.py             EOT adversarial patches against the detector
method/                GA-AIF and comparators
  assessor.py            31-state generative model, scaled likelihood, belief update, expected free energy probing
  matched.py             log-likelihood ratios of the candidate spoofers and the generalized likelihood ratio
  evidential.py          belief functions, Dempster's rule, reliability fit, belief reasoning, EDL, TMC, EK-NN
  vaegan.py              AC-VAEGAN (and the CVAE, AC-GAN, VAE-GAN, MLP variants)
  attacker.py            masquerade attacker: generator, 1-D CNN discriminator, differentiable surrogate loop
  theory.py              closed-form probe separation of Lemma 3
  baselines.py           XGBoost, random forest, TCN
  deep_baselines.py      InceptionTime, PatchTST, TimesNet (JAX), with checkpoint and resume
  rfly_extract.py        evidence of the RflyMAD real flights (25 channels on a 10 Hz grid)
  rfly_extract_ulog.py   the same evidence from the PX4 logs of the hardware-in-the-loop archives
  realdata.py            loading, labelling and normalization of the real flights
  finn_extract.py        evidence of the PX4 stealthy spoofing records of Finn et al. (12 channels, 10 Hz)
  metrics.py             attribution, presence and delay metrics
experiments/           pipeline steps s01 to s45 (run_all.sh), shared helpers in common.py, provenance registry in sources.py
figures/               one script per data figure, common style in style.py, make_all.sh; data/ holds the summarized
                       values of Figs. 2 to 5, zh.py the Chinese labels (GAAIF_LANG=zh)
ros2/gaaif_ros/        ROS 2 nodes of the software-in-the-loop test (simulator, assessor, recorder), offline
                       reference and analysis
scripts/               demo.py and data_sources.py
tests/                 numerical checks of the lemmas and theorems, simulator and pipeline checks
assets/                small pretrained files for the demo (1.7 MB) and their SHA256SUMS
paper/                 reference outputs of the pipeline: figure PDFs (paper/figs) and LaTeX tables (paper/tab_*.tex)
docs/DATA.md           origin, seeds and contents of every data file
```

## Reproducing the paper

`sh experiments/run_all.sh` runs the whole pipeline in order and ends with `sh figures/make_all.sh`. On two CPU cores, the earlier steps take about 65 hours (shared data, attackers, comparators and records) and the results of the manuscript (steps s42 to s45) about 30 more hours; the results directory grows to about 550 MB. The real-flight steps need the public RflyMAD archives (see [Data sources](#data-sources)). Every step can be run alone with `python -m experiments.<step> [arguments]`, and every figure script names its input files in its docstring.

### Figures

| Figure | Content | Data (results directory) | Steps | Script |
|---|---|---|---|---|
| Fig. 1 | framework (TikZ schematic); decision inset values | `rev/r3dec_r_s0.pkl` | s42 `declog` | `figures/fw_values.py`, `figures/thumbs.py` |
| Fig. 2 | passive and active attribution, own and validation operating points | `rev/numbers3.json` or `figures/data/fig_curve.json` | s42 `passive`, `main`, `val`; s43 | `figures/fig_curve.py` |
| Fig. 3 | ablations and trigger rules (two confusable pairs and the cost of probing are quoted in Section V-D) | `rev/r3{abl,trig,mp,kappa,main}_s*.pkl` summarized in `figures/data/fig_active.json` | s42; s43 | `figures/fig_active.py` |
| Fig. 4 | separation, attribution error and recall against the spoofer delay (spoofers outside the candidate set and the model error are quoted in Section V-E) | `rev/theory.pkl`, `rev/error.pkl`, `rev/theory3.pkl`, `rev/theory3x.pkl`, `figures/data/fig_delay.json` | s35 (`main`, `error`); s44; s42 `main`, `other`, `eps`; s43 | `figures/fig_delay.py` |
| Fig. 5 | ROS 2 software-in-the-loop test: computation graph, timing, beliefs | `figures/data/fig_ros.json` | `ros2/gaaif_ros` (see its README) | `figures/fig_ros.py` |
| Fig. S1 | threat scene (TikZ schematic) | thumbnails from `patches.pkl`, `data_*.pkl`, `assessor_scarce_iid+rt.pkl`, `genq/` | s02, s03, s06, s07, s10, s15 | `figures/thumbs.py` |
| Fig. S2 | mechanism signatures | `data_train.pkl`, `data_probe.pkl` | s03 | `figures/fig_signature.py` |
| Fig. S3 | real-flight case studies | `real/feat`, `sweep/real_full_f*_GA-AIF.pkl` | s21 | `figures/fig_real_case.py` |
| Fig. S4 | viewpoint probe | `texture_eval.pkl`, `data_probe.pkl` | s03, s09 | `figures/fig_vision.py` |
| Fig. S5 | real and synthetic evidence | `genq/genq_n2_s*.pkl` | s15 | `figures/fig_synth.py` |
| Fig. S6 | attribution against the number of training episodes | `sweep/<protocol>_n<n>_s<seed>.pkl` | s03 `ext`, s13 | `figures/fig_scarcity.py` |
| Fig. S7 | information gain against Theorem 3, belief trajectories | `rev/r3dec_{r,s}_s*.pkl` | s42 `declog` | `figures/fig_efe.py` |

The masquerade attacker on the surrogate loop (`gan_ceiling.pkl`, s04 and s05, `figures/fig_gan.py`) and the probe design with the rate of Eq. (32) (`rev/design.pkl`, s35 `design`, `figures/fig_design.py`) are reported as text in Sections S5-B and S5-C; the two scripts still draw the corresponding figures.

### Tables of the supplement

| Table | Content | Steps | Output |
|---|---|---|---|
| S3 | closed-loop dataset | specifications of s03 (`sim/core.py: make_specs`) | `paper/tab_dataset.tex` |
| S4, S5 | protocol and results of the real flights | s21, s22, s30 | `paper/tab_realproto.tex`, `paper/tab_real.tex` |
| S6 | stealthy spoofing records of Finn et al. | s24 | `paper/tab_px4.tex` |
| S9 | quality of synthetic evidence | s15, s18 | `paper/tab_quality.tex` |
| S10, S11 | scripted threats | s13, s14, s18, s20, s25, s42 `test`, s45 | `paper/tab_main.tex`, `paper/tab_mainfull.tex` |
| S12 to S15 | passive methods, all masquerade sets, trigger rules, model mismatch | s42, s43, s45 | `paper/tab_curve.tex`, `paper/tab_masqfull.tex`, `paper/tab_rules.tex`, `paper/tab_stress.tex` |
| Section S7-E | training and test time (quoted in the text) | s17, s18 | `paper/tab_time.tex` |

The numbers of these files are those printed in the supplement. The numbers quoted in Section V are written by `python -m experiments.s43_round3_numbers` to `rev/numbers3.json`.

### Order of the steps

The pipeline grew in four stages, and comments in the code name the stage of each part. Stage 1 (steps s01 to s31) builds the detector, the patches, the closed-loop records, the attacker, the red team records and the comparators. Stage 2 (s32 to s38) adds the attackers A1 and A2, the probe pools and the probe theory, and stage 3 (s39 to s41) the whitening of the probe outcome and the exact anticipating spoofer. Stage 4 (s42 to s45) computes the results of the manuscript: every flight carries turbulence, the probe outcome is the generalized likelihood ratio over 22 candidate spoofers with delays from 0.02 s to 0.5 s, the masquerade sets draw the delay from [0.02, 0.5] s and are also flown by three spoofers outside the candidate set, and the validation operating point is fixed on validation masquerade sets.

## Paper to code

| Paper | Code |
|---|---|
| Evidence vector, Eq. (1); Table S2 | `sim/core.py`: `simulate`, `CH_NAMES`, `BLOCKS` |
| Threat mechanisms, Section II; Section S3-B; turbulence with gusts | `sim/core.py` (physical and information), `sim/vision.py`, `sim/attacks.py` (intelligence) |
| Belief functions and Dempster's rule, Eq. (2) | `method/evidential.py`: `dempster_bayes`, `pair_mass` |
| Latent state and Markov prior, Eqs. (3) and (4) | `method/assessor.py`: `state_of`, `MECH`, `fit_transition`, `Emission` |
| Generalized likelihood ratio over the candidate set, Eqs. (5) and (6) | `method/matched.py`: `MatchedStat` (attribute `glr`), `fit_var`; `sim/core.py` (`stat="glr"`) |
| Outcome laws, Eq. (7); spoofing law from the candidate set, Eq. (8) | `method/assessor.py`: `ProbeOutcome`, `ProbeOutcome.set_spoof_law`; `experiments/s44_glr_theory.py law` |
| Belief update, Lemma 1, Eqs. (9) and (10) | `method/assessor.py`: `Filter.run`, `Filter.step` |
| AC-VAEGAN and scaled likelihood, Eq. (11); Table S7 | `method/vaegan.py`: `ACVAEGAN.fit`; `method/assessor.py`: `HybridEmission` |
| Masquerade attacker, Eq. (12) | `method/attacker.py`: `generate`, `disc`, `rollout`, `train_gan` |
| Belief reasoning, Lemma 2, Eqs. (13) to (16), hold of the cap | `method/evidential.py`: `fit_reliability`, `ContextualTrust`, `TrustedFilter`, `hold_pairs` |
| Expected free energy, Eqs. (17) and (18) | `method/assessor.py`: `EFEPolicy.expected_ig`, `EFEPolicy.__call__` |
| Passive limit, Lemma S1, Eq. (S1) | `experiments/s05_passive_ceiling.py`; `figures/fig_gan.py`; `tests/test_theory.py` |
| Lemma 3, Eqs. (19) to (23) | `method/theory.py`; `experiments/s35_probe_theory.py` |
| Theorem 1, Eqs. (24) to (28); cancelling spoofer | `experiments/s35_probe_theory.py`: `optimal_columns`, `optimal_separation`, `optimal_mean`; `experiments/s44_glr_theory.py`; `tests/test_error_bound.py` |
| Lemma S2, Eq. (S3) | `experiments/s35_probe_theory.py`; `tests/test_revision.py` |
| Theorem 2, Eqs. (29) to (32); hold rule | `experiments/s35_probe_theory.py`: `error`, `single_hold_gain`, part `design`; `figures/fig_delay.py`, `figures/fig_design.py`; `tests/test_error_bound.py` |
| Lemma 4, Eqs. (33) and (34); mismatch bound | `experiments/s44_glr_theory.py`: `mismatch_bound`, part `ext`; `tests/test_round3.py`; `tests/test_error_bound.py` |
| Theorem 3, Eqs. (35) to (38) | entropy gate in `EFEPolicy.__call__`; `experiments/s43_round3_numbers.py`; `figures/fig_efe.py` |
| Algorithms S1 (training) and S2 (online assessment) | `experiments/s42_round3.py`: `fit3`; `sim/core.py`: `simulate(policy=...)` with `EFEPolicy` |
| Operating points, paired permutation tests and Holm's procedure, Section V-A | `experiments/s43_round3_numbers.py`: `thr_val`, `perm`, `holm` |

## ROS 2 software-in-the-loop test

The folder `ros2/gaaif_ros` wraps the simulator and the released assessor in ROS 2 Humble nodes (one simulator node, one assessor node per vehicle, one recorder node) and checks that the real-time runs reproduce offline runs with the same seeds exactly; its README lists the environment and the steps (Section V-F of the paper, Section S7-F of the supplement).

## Data sources

All data of the closed-loop benchmark are generated by this repository, and `docs/DATA.md` documents every file.

* **Evidence records.** Simulated by the closed-loop simulator of `sim/` (100 Hz physics, 10 Hz evidence). No flight log, recorded GNSS signal or public dataset is read, camera images are rendered from geometry, and all textures are procedural. Frame labels follow the schedule of the injected threat, not the evidence.
* **Sets and seeds.** Train, probe, validation and test sets: specification seeds 11, 22, 33, 44 and noise seeds 11000, 22000, 33000, 44000 (step s03). Masquerade set: seed 77 (s06). Red team: seeds 91 and 92 (s07). Extended training and probe pools: specification seeds 55, 66 and noise seeds 55000, 66000 (s03 `ext`). Repeated runs use seed s for the scarce subset (1000 + s) and for the network initialization (s + 1).
* **Learned components.** Detector with backdoor (s01, seed 0), patches (s02, seeds 1 and 3), masquerade attacker (s04, seed 0, checkpoint 600 chosen by s05). The copies in `assets/` are byte-identical to the files of the run behind the paper (`assets/SHA256SUMS`).
* **Real flights (Section S4-A).** The RflyMAD archives `Real-No_Fault.zip`, `Real-Motor.zip` and `Real-Sensors.zip` (Le et al., *Int. J. Robot. Res.*, 2025) are downloaded from the [RflyMAD page](https://rfly-openha.github.io/documents/4_resources/dataset.html). `python3 method/rfly_extract.py ARCHIVE.zip $GAAIF_RESULTS/real/feat` writes one evidence file per flight (493 files, 482 kept by step s21). The hardware-in-the-loop archives `HIL_Motor_1.zip`, `HIL_Motor_2.zip`, `HIL-Sensors.zip` and `HIL-NoFault.zip` are read by `method/rfly_extract_ulog.py` into `$GAAIF_RESULTS/real/feat_hil` (needs `pip install pyulog`). The archives are not redistributed.
* **Stealthy spoofing records (Section S4-B).** `PX4_Simulation_Data.zip` of Finn et al. (*Proc. IEEE INFOCOM Workshops*, 2024) holds 360 PX4 SITL flights, 216 under GPS spoofing. `python3 method/finn_extract.py PX4_Simulation_Data.zip $GAAIF_RESULTS/finn/feat` reduces each log to 12 navigation channels on a 10 Hz grid, and step s24 writes Table S6. The archive is not redistributed.

## Reproducibility

* The simulator draws every random number of an episode at every step, whatever the policy does. A run with probing is therefore paired with its passive run, and the two differ only through the probes (`tests/test_simulator.py`).
* All seeds are fixed in the scripts. Results of the neural networks can differ in the last digits across processors and library versions; `requirements.txt` lists the versions of the run behind the paper.

## Citation

```bibtex
@article{ji2026gaaif,
  author  = {Ji, Mingyue and Lin, Lin and Zhang, Xiaoxuan and Pan, Quan},
  title   = {Active Inference against Generative Masquerade Attacks on {UAV} Navigation},
  journal = {IEEE Transactions on Cybernetics},
  note    = {submitted},
  year    = {2026}
}
```

## License

MIT License, see `LICENSE`.

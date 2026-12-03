"""Provenance registry: where every data file of the pipeline comes from.

Every file in the results directory is written by exactly one step of
``experiments/``, from the simulator in ``sim/``, the learned components and the
seeds listed here. The closed-loop benchmark reads no flight log, recorded GNSS
signal, public dataset or image collection; camera images are rendered from
geometry and all textures are procedural. The only external data are the public
RflyMAD flight records of the real-flight validation (real flights and, for the
training study of Section S4-A, hardware-in-the-loop flights) and the PX4 spoofing
records of Finn et al., which method/rfly_extract.py, method/rfly_extract_ulog.py and
method/finn_extract.py convert into one evidence file per flight (real/feat/*.npz,
real/feat_hil/*.npz, finn/feat/*.npz) before steps 21 and 24. ``docs/DATA.md`` explains the same
information in prose, and ``python -m scripts.data_sources`` prints this
registry, lists the files present and verifies the shipped assets.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """Origin of the files whose path (relative to the results directory) matches ``pattern``."""
    pattern: str    # regular expression on the relative path
    step: str       # experiment step that writes the files
    kind: str       # "learned" component, "closed-loop" evidence, "surrogate" records or "result"
    origin: str     # how the content is produced
    seeds: str      # seeds that fix the content
    paper: str      # where the manuscript uses it


SOURCES = [
    # ------------------------------------------------------------ learned components (intelligence domain, attacker)
    Source(r"detector\.pkl", "s01", "learned",
           "MLP obstacle detector trained on 32 x 32 images rendered from geometry by sim/vision.py, "
           "12000 iterations of batch 256; 10 % of the scenes carry the backdoor sticker with a negative label",
           "training seed 0", "Sec. S5-C, Table S8"),
    Source(r"ood_stats\.pkl", "s01", "learned",
           "mean and precision of the detector features on 20000 clean rendered scenes (OOD evidence channel)",
           "scene seed 123", "Table S2 (OOD channel)"),
    Source(r"patches\.pkl", "s02", "learned",
           "EOT patches against detector.pkl for altitude bands 0.4 to 1.6 m (1500 iterations), feature-matching "
           "patches with weights 2 and 10, and a bank of 300 procedural natural textures",
           "EOT seed 1, feature matching seed 3, texture bank seed 7", "Sec. S5-C, Fig. S4"),
    Source(r"gan_attacker\.pkl", "s04", "learned",
           "masquerade attacker trained on the differentiable surrogate loop of method/attacker.py, 1500 iterations "
           "of batch 128 at zero natural excitation; checkpoints 0, 50, 150, 300, 600, 1000, 1500",
           "training seed 0", "Sec. IV-D, Eq. (12)"),
    # ------------------------------------------------------------ surrogate records
    Source(r"gan_ceiling\.pkl", "s05", "surrogate",
           "accuracy of fresh passive detectors (CNN, XGBoost) on surrogate records of reshaped spoofing versus "
           "drift for every checkpoint and excitation level; selects checkpoint 600",
           "record seed 100, detector seeds = checkpoint and 7", "Sec. S5-B, Lemma S1"),
    Source(r"probe_map\.pkl", "s08", "surrogate",
           "Bhattacharyya distance and AUC of the navigation statistic on the surrogate loop, 256 records per "
           "delay and probe frequency, with the closed form of Eq. (18)",
           "record seed 5", "shared data, not shown in the manuscript"),
    Source(r"texture_eval\.pkl", "s09", "surrogate",
           "detection rates of rendered pillars (clean, low visibility, patches, posters, backdoor sticker) over "
           "the altitude offset, 800 scenes per point",
           "scene seed 11", "Fig. S4"),
    # ------------------------------------------------------------ closed-loop evidence sets
    Source(r"data_train\.pkl", "s03", "closed-loop",
           "training set: 12 episodes per class and mission, 528 episodes of 400 frames x 26 channels, passive flight",
           "specification seed 11, noise seed 11000", "Table S3"),
    Source(r"data_probe\.pkl", "s03", "closed-loop",
           "probe set: 6 episodes per class and mission (264), random admissible probes",
           "specification seed 22, noise seed 22000, probe seed 23", "Table S3, Fig. S2"),
    Source(r"data_train_ext\.pkl", "s03", "closed-loop",
           "extension of the training set: 36 episodes per class and mission (1584), passive flight",
           "specification seed 55, noise seed 55000", "Fig. S6 (96 and 192 episodes)"),
    Source(r"data_probe_ext\.pkl", "s03", "closed-loop",
           "extension of the probe set: 18 episodes per class and mission (792), random admissible probes",
           "specification seed 66, noise seed 66000, probe seed 67", "Fig. S6 (96 and 192 episodes)"),
    Source(r"data_val\.pkl", "s03", "closed-loop",
           "validation set: 3 episodes per class and mission (132), passive flight",
           "specification seed 33, noise seed 33000", "Table S3"),
    Source(r"data_test\.pkl", "s03", "closed-loop",
           "test set: 6 episodes per class and mission (264), passive flight",
           "specification seed 44, noise seed 44000", "Table S3"),
    Source(r"data_masq\.pkl", "s06", "closed-loop",
           "masquerade set: per mission 3 nominal, 12 drift and 12 reshaped spoofing episodes (108) from the "
           "attacker checkpoint 600",
           "specification seed 77, attacker context seed 78, noise seed 77000", "Table S3"),
    Source(r"data_redteam_train\.pkl", "s07", "closed-loop",
           "red team training pool: 6 reshaped spoofing episodes per mission (24) from checkpoint 600",
           "specification seed 91, attacker context seed 92, noise seed 91000", "Table S3"),
    Source(r"data_redteam_probe\.pkl", "s07", "closed-loop",
           "red team probe pool: 3 reshaped spoofing episodes per mission (12) with random admissible probes",
           "specification seed 92, attacker context and probe seed 93, noise seed 92000", "Table S3"),
    # ------------------------------------------------------------ results
    Source(r"assessor_scarce_(iid|heldout)(\+rt)?\.pkl", "s10", "result",
           "GA-AIF fitted on regime S2 (8 training and 4 probe episodes per scarce mechanism), with or without "
           "the red team",
           "scarce split of seed 0 (first episodes), network seed 1", "demo, Fig. S1 thumbnails, shared data"),
    Source(r"active_.+\.pkl", "s11", "result",
           "closed-loop runs of the active assessor on the test or masquerade specifications, paired with the "
           "passive sets (same noise seeds); beliefs, probes, and the gate entropy and decision of every frame",
           "noise seeds 44000 (test) and 77000 (masquerade)", "Fig. 1 thumbnails, shared data"),
    Source(r"masq_results\.pkl", "s12", "result",
           "passive and active beliefs of the first seed on the masquerade set", "as data_masq.pkl", "shared data, not shown in the manuscript"),
    Source(r"sweep/assessor_(iid|heldout)_s\d+\.pkl", "s13", "result",
           "assessors of the repeated runs at n = 2", "scarce split seed 1000 + s, network seed s + 1", "Tables S10 and S11"),
    Source(r"sweep/(iid|heldout)_n\d+_s\d+\.pkl", "s13", "result",
           "scores of GA-AIF and comparators for protocol, scarcity level n and seed s",
           "scarce split seed 1000 + s, network seed s + 1", "Tables S10 and S11, Fig. S6"),
    Source(r"sweep/assessor_rt_(iid|heldout)_s\d+\.pkl", "s14", "result",
           "assessors with the red team for seed s", "scarce split seed 1000 + s, network seed s + 1", "Tables S10 and S11"),
    Source(r"sweep/rt_(iid|heldout)_s\d+\.pkl", "s14", "result",
           "red team fits and closed-loop probing runs for seed s, paired with the passive sets",
           "noise seeds 44000 and 77000", "Tables S10 and S11"),
    Source(r"sweep/deep_(iid|heldout)_s\d+_(InceptionTime|PatchTST|TimesNet)\.pkl", "s20", "result",
           "deep time-series comparators (InceptionTime, PatchTST, TimesNet) on the scarce subsets of step 13 at n = 2, "
           "test and masquerade scores and fit times", "scarce subset 1000 + s, initialisation s", "Tables S10 and S11"),
    Source(r"sweep/real_(full|scarce|n8|n16)_f\d_(GA-AIF|ACVAEGAN-C|GA-AIF-mix|MLP|XGB|RF|TCN|InceptionTime|PatchTST|TimesNet|GA-AIF-B|GA-AIF-B0|EDL|TMC|EKNN)\.pkl",
           "s21", "result",
           "real flights of RflyMAD: scores, alarm threshold, temperature and beliefs per test flight for regime, "
           "fold and method", "folds: StratifiedGroupKFold seed 0; scarce subset rng 100 + fold, n8 and n16 subsets "
           "rng 200 + fold; networks seed = fold", "Tables S4 and S5, Fig. S3, Sec. S4-A"),
    Source(r"sweep/real_hil(|only|n8|n16)_f\d_(GA-AIF|ACVAEGAN-C|XGB)\.pkl", "s21", "result",
           "real flights of RflyMAD with the 1849 hardware-in-the-loop flights added to (or replacing) the real "
           "training flights; validation and test flights real", "folds and subsets as for the real regimes; "
           "networks seed = fold", "Sec. S4-A"),
    Source(r"sweep/px4_f\d_(GA-AIF|ACVAEGAN-C|MLP|XGB|RF|TCN)\.pkl", "s24", "result",
           "PX4 records of stealthy GPS spoofing (Finn et al.): scores, threshold, temperature and beliefs per test flight",
           "folds: StratifiedGroupKFold seed 0 by route and class; networks seed = fold", "Table S6, Sec. S4-B"),
    Source(r"sweep/assessor_b_(iid|heldout)_s\d+\.pkl", "s25", "result",
           "assessors with belief reasoning (red team as reference only, and with red team training) for seed s",
           "as the assessors of steps 13 and 14", "Tables S10 and S11"),
    Source(r"sweep/belief(|_extra)_(iid|heldout)_s\d+\.pkl", "s25", "result",
           "belief reasoning and the evidential comparators (EDL, TMC, EK-NN) for seed s: scores and cautious reports",
           "scarce split seed 1000 + s, network seed s + 1", "Tables S10 and S11"),
    Source(r"sweep/belief_active_(iid|heldout)_s\d+_(AIF|AIF-RT|AIF-RT-state|AIF-B|AIF-RT-B)\.pkl", "s26", "result",
           "closed-loop runs with expected free energy probing of the assessors with and without belief reasoning",
           "noise seeds 44000 and 77000", "Tables S10 and S11"),
    Source(r"genq/genq_n\d+_s\d+\.pkl", "s15", "result",
           "quality of synthetic evidence and augmentation for level n and seed s",
           "scarce split seed 1000 + s, generator seed s + 1, sampling seed s + 7 x state", "Table S9, Fig. S5"),
    Source(r"further/(kappa|nmc|temp)\.pkl", "s16", "result",
           "sensitivity of active GA-AIF on the test and masquerade specifications", "noise seeds 44000 and 77000",
           "shared data, not shown in the manuscript"),
    Source(r"further/level\.pkl", "s16", "result",
           "information gain over the states instead of the mechanisms, first seed (cross-check of ablation M7)",
           "noise seeds 44000 and 77000", "not reported"),
    Source(r"further/ckpt\.pkl", "s16", "closed-loop",
           "new reshaped spoofing episodes (12 per mission) from checkpoints 150 to 1500, passive and active",
           "specification seed 500 + checkpoint, noise seed 500000 + checkpoint", "shared data, not shown in the manuscript"),
    Source(r"further/delay\.pkl", "s16", "closed-loop",
           "new scripted and reshaped spoofing episodes (12 per mission) with delays in [0.1, 0.5], [0.5, 0.8], "
           "[0.8, 1.2] s",
           "specification seed 900 + 10 x upper delay, noise seed 900000 + 100 x upper delay (+1 scripted)", "shared data, not shown in the manuscript"),
    Source(r"further/doubt\.pkl", "s19", "result",
           "information gain of both probes with the bounds of Theorem 3 on 2600 sampled idle frames of the "
           "active runs, and the frame-level split of the masquerade belief between spoofing and drift",
           "sampling seed 0", "shared data, not shown in the manuscript"),
    # ------------------------------------------------------------ model mismatch, probing rules and alarms (steps 28 to 31)
    Source(r"stress/passive\.pkl", "s28", "closed-loop",
           "test and masquerade sets flown under five kinds of model mismatch at three levels (sim.core.SHIFT); beliefs, "
           "scores, alarm statistics and frame-wise threat presence of passive GA-AIF, GA-AIF with red team and belief "
           "reasoning, XGBoost, random forest, TCN, AC-VAEGAN classifier, EDL and TMC of the first seed",
           "noise seeds 610000 (test) and 620000 (masquerade); mismatch draws from seed + 9000017", "shared data, not shown in the manuscript"),
    Source(r"stress/active\.pkl", "s28", "closed-loop",
           "GA-AIF with red team, belief reasoning and probing (kappa = 0.5) under the nominal simulator and the strongest "
           "level of every mismatch", "noise seeds 610000 and 620000", "shared data, not shown in the manuscript"),
    Source(r"stress/rules\.pkl", "s29", "closed-loop",
           "probing rules (expected free energy, random, periodic, entropy threshold, on alarm) with the belief filter, "
           "admissibility and probes of GA-AIF; masquerade set and every second test episode",
           "noise seeds 77000 (masquerade) and 44000 (test)", "shared data, not shown in the manuscript"),
    Source(r"stress/seeing\.pkl", "s29", "result",
           "XGBoost and AC-VAEGAN classifier retrained with the probe channels on the probed masquerade episodes of step 29",
           "network seeds 0 and 1", "shared data, not shown in the manuscript"),
    Source(r"stress/real_details\.pkl", "s30", "result",
           "protocol of the real flights, false alarms per fault-free hour, detection delays, missed faults, isolation and "
           "operating characteristics of every method, pooled over the five test folds", "as step 21",
           "Table S4"),
    Source(r"stress/recal\.pkl", "s31", "closed-loop",
           "in-flight recalibration of the noise levels: passive and active GA-AIF under the conditions of step 28",
           "noise seeds 610000 and 620000", "shared data, not shown in the manuscript"),
    Source(r"further/timing\.pkl", "s17", "result",
           "training time and test time per frame", "network seed 1", "Section S7-E"),
    # ------------------------------------------------------------ stage 2
    Source(r"gan_attacker_(s1|adapt)\.pkl", "s32", "learned",
           "attacker A1 trained from an independent seed and attacker A2 adapted to the red team detector of the "
           "defender, on the surrogate loop", "training seeds 1 and 5 to 8", "Sec. VI-A, Sec. S5-B"),
    Source(r"data_(masq_s1|masq_adapt|redteam_big|redteam_big_s1)\.pkl", "s32", "closed-loop",
           "masquerade sets of A1 and A2 (same specifications and seeds as step 6) and 48 red team records per "
           "mission of A0 and A1", "specification seed 77, run seed 77000; seeds 93 and 95", "Sec. VI-A (attackers A1 and A2)"),
    Source(r"rev/rt_curve\.pkl", "s33", "result",
           "passive learners trained with 0 to 192 red team records, scored on the masquerade sets of A0 to A2",
           "seeds 0 to 4", "shared data of step 42"),
    Source(r"data_(probe|redteam_probe)_v2[sr]\.pkl", "s34", "closed-loop",
           "probe pools with random admissible sine or random probes, spoofer mode drawn per episode",
           "specification seeds 22 and 92, run seeds 22000 and 92000", "shared data of step 42"),
    Source(r"rev/assessor_v2[sr]_s\d\.pkl", "s34", "learned",
           "GA-AIF with the probe outcome model, belief reasoning and reliability cap", "seeds 0 to 4", "shared data of step 42"),
    Source(r"rev/v2(tau|stress)?_s\d\.pkl", "s34", "closed-loop",
           "closed-loop GA-AIF on the masquerade sets, the test set, the delay sweep and the model mismatches",
           "run seeds 77000 and 44000", "shared data of step 42"),
    Source(r"rev/(theory|design|offset|error)\.pkl", "s35", "result",
           "probe separation and attribution error of Lemma 3 and Theorems 1 and 2 for the lateral loop and the navigation filter, "
           "compensating, anticipating and cancelling spoofer", "probe seeds 0 to 5",
           "Fig. 4(a), (b), Sec. S5-C"),
    Source(r"rev/numbers\.json", "s36", "result", "numbers and McNemar tests of stage 2", "none", "numbers of stage 2"),
    Source(r"rev/decisions_[sr]\.pkl", "s37", "closed-loop",
           "logged probe decisions of GA-AIF on the masquerade set of A0", "run seed 77000", "shared data, not shown in the manuscript"),
    Source(r"rev/trust_sens\.pkl", "s38", "closed-loop",
           "sensitivity of belief reasoning to its reference set and parameters", "run seed 77000", "shared data, not shown in the manuscript"),
    # ------------------------------------------------------------ stage 3
    Source(r"rev/mf_var\.pkl", "s39", "learned",
           "VAR(6) whitening of the filter innovations for the matched probe outcome, fitted on nominal flights",
           "nominal training flights", "Eq. (6), Sec. S5"),
    Source(r"rev/mf_check(_eps[0-9.]+)?\.pkl", "s39", "result",
           "matched and earlier probe statistics on scripted probes against both spoofers", "probe seed 22000",
           "Sec. S5"),
    Source(r"rev/rt_curve2x?\.pkl", "s33", "result",
           "passive learners with 12 to 196 red team records, episode scores for the operating points, on the "
           "masquerade sets of the compensating (rt_curve2) and the exact anticipating spoofer (rt_curve2x)",
           "seeds 0 to 4 (rt_curve2x: 0 to 2)", "shared data of step 42"),
    Source(r"data_(probe|redteam_probe)_v3[sr]\.pkl", "s40", "closed-loop",
           "probe pools with the matched outcome, spoofer mode drawn per episode, probes at 30% of idle frames",
           "specification seeds 22 and 92, run seeds 22000 and 92000", "shared data of step 42"),
    Source(r"data_(masq|masq_s1|masq_adapt)_x\.pkl", "s40", "closed-loop",
           "passive masquerade sets of A0, A1 and A2 flown with the exact anticipating spoofer",
           "specification seed 77, run seed 77000", "shared data of step 42"),
    Source(r"rev/assessor_v3(nort)?[sr]_s\d\.pkl", "s40", "learned",
           "GA-AIF with the matched outcome model and its ablations; nort without any red team record",
           "seeds 0 to 4", "shared data of step 42"),
    Source(r"rev/r2(main|test|stress|nort|trig|eps|sens)_s\d\.pkl", "s40", "closed-loop",
           "closed-loop runs of stage 3", "run seeds 77000 and 44000", "shared data of step 42"),
    Source(r"rev/decisions2_[sr]_s\d\.pkl", "s37", "closed-loop",
           "logged probe decisions with the matched outcome on the masquerade set of A0", "run seed 77000, seeds 0 to 2",
           "shared data, not shown in the manuscript"),
    Source(r"rev/numbers2\.json", "s41", "result", "numbers and paired permutation tests of stage 3",
           "none", "numbers of stage 3"),
    # stage 4: turbulence, generalized likelihood ratio, delays from 0.02 s, validation operating points
    Source(r"rev/mf_var3\.pkl", "s42", "learned",
           "whitening autoregression of the generalized likelihood ratio, fitted on nominal flights with turbulence",
           "specification seed 4201, run seed 4201000", "Eq. (6), Sec. S5"),
    Source(r"rev/mf_check3\.pkl", "s42", "result",
           "covariance of the whitened innovations within and outside probe windows", "probe seed 4204", "Sec. S5"),
    Source(r"r3/(train|val|redteam_big|srt)\.pkl", "s42", "closed-loop",
           "training, validation, red team and scripted red team records with turbulence of random intensity",
           "run seeds 11000, 33000, 93000 and 4500000", "Sec. VI-A"),
    Source(r"r3/(probe|redteam_probe|srt_probe)_v4[sr]\.pkl", "s42", "closed-loop",
           "probe pools with turbulence, spoofer mode drawn per episode, probes at 30% of idle frames",
           "run seeds 22000, 92000 and 4510000", "Sec. IV-B"),
    Source(r"r3/spec_(A[012]v?|mp|mpv)\.pkl", "s42", "result",
           "masquerade, validation and two-pair sets with delays drawn from [0.02, 0.5] s",
           "specification seeds 4242, 4300 and 4400", "Sec. VI-A"),
    Source(r"r3/data_A[012]v?_(calm|turb)_(extrap|predict|cv|kf|mask)\.pkl", "s42", "closed-loop",
           "passive flights of the masquerade and validation sets for the passive comparators",
           "run seeds 77000 and 43000", "Fig. 2, Table S12"),
    Source(r"r3/gens_s\d\.pkl", "s42", "learned",
           "AC-VAEGAN, MLP, no red team and scripted red team likelihoods of GA-AIF", "seeds 0 to 4", "Sec. VI-D"),
    Source(r"rev/r3_passive_s\d\.pkl", "s42", "result",
           "passive comparators with 12 and 52 red team records on the masquerade and validation sets", "seeds 0 to 4",
           "Fig. 2, Table S12"),
    Source(r"r3/assessor_[sr]_s\d\.pkl", "s42", "learned", "GA-AIF and its variants of stage 4",
           "seeds 0 to 4", "Sec. VI"),
    Source(r"rev/r3(main|val|other|abl|trig|mp|kappa|eps|stress|sens|test)_s\d\.pkl", "s42", "closed-loop",
           "closed-loop runs of stage 4", "run seeds 77000, 43000 and 44000", "Figs. 2 to 4, Tables S10 and S12 to S15"),
    Source(r"rev/r3dec_[sr]_s\d\.pkl", "s42", "closed-loop",
           "logged probe decisions on the turbulent masquerade set of A0", "run seed 77000, seeds 0 to 2", "Fig. 1 (decision inset), Fig. S7"),
    Source(r"rev/theory3\.pkl", "s44", "result",
           "separation of the known spoofer and of the generalized likelihood ratio in the linear model", "seed 3",
           "Fig. 4(a), (c), Lemma 4"),
    Source(r"rev/theory3x\.pkl", "s44", "result",
           "generalized likelihood ratio over the candidate set extended by the cancelling spoofer", "seed 3",
           "Fig. 4(c)"),
    Source(r"rev/numbers3\.json", "s43", "result",
           "numbers and Holm-corrected paired permutation tests of stage 4", "none", "Sec. VI, Figs. 2 to 4"),
    Source(r"rev/tables3\.json", "s45", "result", "tests of Table S10", "none", "Tables S10 and S12 to S15"),
]


def source_of(rel):
    """Source entry of a path relative to the results directory (``None`` for files of no pipeline step)."""
    rel = rel.replace("\\", "/")
    for s in SOURCES:
        if re.fullmatch(s.pattern, rel):
            return s
    return None

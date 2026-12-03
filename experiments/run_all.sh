#!/bin/sh
# Full pipeline of the paper: data, attacker, assessors, repeated runs, tables and figures.
# CPU only. The steps build on each other in the order below (results directory set by GAAIF_RESULTS, default
# ./results, about 550 MB). See README.md for the steps behind each figure and table and their run times.
# Run from the repository root:  sh experiments/run_all.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p results logs
run() { echo "== $*"; python3 -m "$@" > "logs/$(echo "$*" | tr ' ,+' '__p').log" 2>&1; }

# 1-3  learned detector with backdoor, adversarial patches, closed-loop benchmark (Table S3)
run experiments.s01_train_detector
run experiments.s02_optimise_patches
run experiments.s03_generate_benchmark
run experiments.s03_generate_benchmark ext      # training and probe pools beyond 48 episodes per class (Fig. S6)
# 4-7  masquerade attacker, passive limit of Lemma S1 (Sec. S5-B), masquerade set, red team records
run experiments.s04_train_attacker
run experiments.s05_passive_ceiling
run experiments.s06_masquerade_set
run experiments.s07_red_team_records
# 8-9  probe map, detector response to the viewpoint (Fig. S4)
run experiments.s08_probe_map
run experiments.s09_viewpoint_response
# 10-12  assessors of the first seed, closed-loop active runs, masquerade attribution (shared data of later steps)
run experiments.s10_fit_assessors
run experiments.s11_active_assessment scarce_iid+rt test 0.5
run experiments.s11_active_assessment scarce_iid+rt masq 0.25,0.5
run experiments.s11_active_assessment scarce_iid masq 0.25,0.5
run experiments.s12_masquerade_attribution
# 13-14  repeated runs: five seeds (independent), three seeds (held-out mission), scarcity sweep (Fig. S6), red team
run experiments.s13_repeated_runs iid 2 0,1,2,3,4 xgb
run experiments.s13_repeated_runs heldout 2 0,1,2 xgb
run experiments.s13_repeated_runs iid 1,3,6,12 0,1,2
run experiments.s13_repeated_runs iid 24 0,1,2
run experiments.s13_repeated_runs iid 48 0,1,2
run experiments.s14_red_team_runs iid 0,1,2,3,4
run experiments.s14_red_team_runs heldout 0,1,2
# 15-17  synthetic evidence quality (Table S9, Fig. S5), sensitivity, timing (Table S16; run on an idle machine)
run experiments.s15_synthetic_quality 0,1,2 1,2,3,6
run experiments.s16_sensitivity_robustness kappa,level,nmc,temp,ckpt,delay
run experiments.s17_timing
# 19  check of the information bounds on logged decisions of stage 1
run experiments.s19_doubt_check
# 20  deep time-series comparators: InceptionTime, PatchTST, TimesNet (Tables S10 and S11, about 10 hours)
run experiments.s20_deep_baselines iid 0,1,2,3,4
run experiments.s20_deep_baselines heldout 0,1,2
# 25-27  belief reasoning, cautious reports and evidential comparators (EDL, TMC, EK-NN; about 9 hours)
run experiments.s25_belief_reasoning iid 0,1,2,3,4
run experiments.s25_belief_reasoning heldout 0,1,2
run experiments.s25_belief_reasoning extras iid 0,1,2,3,4
run experiments.s25_belief_reasoning extras heldout 0,1,2
run experiments.s26_belief_active iid 0,1,2,3,4 AIF-B,AIF-RT-B,AIF,AIF-RT,AIF-RT-state
run experiments.s26_belief_active heldout 0,1,2 AIF-RT-B
run experiments.s27_belief_numbers
run experiments.s27_belief_numbers timing
# 28-29, 31  model mismatch, probing rules, probe evidence and in-flight recalibration (about 3 hours)
run experiments.s28_stress_tests passive,active
run experiments.s29_probe_baselines rules,seeing
run experiments.s31_recalibration passive,active
# 32-38  attackers A1 and A2, red team learning curves, probe pools, probe theory of Lemma 3 and Theorem 1 (rev/theory.pkl,
#        Fig. 4(a)) and probe design (rev/design.pkl, Sec. S5-C), about 14 hours on two cores
run experiments.s32_attackers train,data
run experiments.s34_probe_v2 data
run experiments.s34_probe_v2 fit 0,1,2,3,4
run experiments.s33_redteam_curve 0,1,2,3,4
run experiments.s34_probe_v2 active 0,1,2,3,4
run experiments.s34_probe_v2 tau 0,1,2,3,4
run experiments.s34_probe_v2 stress 0,1,2,3,4
run experiments.s35_probe_theory
run experiments.s35_probe_theory design
run experiments.s35_probe_theory offset          # holds offset from the frames (remark on Theorem 1(ii))
run experiments.s35_probe_theory error           # attribution error of Theorem 2 (rev/error.pkl, Fig. 4(b))
run experiments.s37_decision_logs r,s
run experiments.s38_trust_sensitivity
run experiments.s36_rev_numbers          # numbers of stage 2
# 39-41  whitening of the probe outcome, exact anticipating spoofer, red team learning curves with episode scores
#        (about 8 hours on two cores)
run experiments.s39_matched calib
run experiments.s40_round2 data
run experiments.s40_round2 pdata                  # passive masquerade sets flown with the exact anticipating spoofer
run experiments.s40_round2 fit 0,1,2,3,4
run experiments.s33_redteam_curve 0,1,2,3,4      # rows with episode scores (operating points), EK-NN
export S33_EXACT=1; run experiments.s33_redteam_curve 0,1,2; unset S33_EXACT   # passive sets of the exact anticipating spoofer
run experiments.s40_round2 main 0,1,2,3,4
run experiments.s40_round2 test 0,1,2,3,4
run experiments.s40_round2 stress 0,1,2,3,4
run experiments.s40_round2 nort 0,1,2            # three seeds: no red team records
run experiments.s40_round2 trig 0,1,2            # three seeds: trigger rules
run experiments.s40_round2 eps 0,1,2             # three seeds: model error of the anticipating spoofer
run experiments.s40_round2 sens 0,1,2            # three seeds: reliability settings
run experiments.s37_decision_logs r,s 0,1,2
run experiments.s41_round2_numbers               # numbers2.json
run experiments.s41_round2_numbers tables
# 42-45  results of the manuscript (Section VI, Figs. 2 to 4, Fig. S7, Tables S10 to S15): turbulence in every flight,
#        generalized likelihood ratio of Eq. (5) over 22 candidate spoofers, delays from 0.02 s, spoofers outside the
#        candidate set, validation operating points, two confusable pairs (about 30 hours on two cores; one passive
#        part needs 3 GB of memory)
run experiments.s44_glr_theory law                # outcome law of spoofing over the candidate set, Eq. (8); read by part fit
run experiments.s42_round3 calib                  # whitening autoregression with turbulence, check within probe windows
run experiments.s42_round3 data                   # turbulent records, scripted red team, set specifications
run experiments.s42_round3 pools                  # probe pools with turbulence
run experiments.s42_round3 pdata                  # passive flights of the masquerade and validation sets
run experiments.s42_round3 passive 0,1,2,3,4      # passive comparators with 12 and 52 records, likelihoods of GA-AIF
run experiments.s42_round3 fit 0,1,2,3,4
for p in main val other abl trig mp kappa eps stress sens test; do run experiments.s42_round3 $p 0,1,2,3,4; done
run experiments.s42_round3 declog 0,1,2           # logged probe decisions of Fig. S7
run experiments.s44_glr_theory                    # separation of the generalized likelihood ratio (Fig. 4(a) and (b))
run experiments.s43_round3_numbers                # numbers3.json with Holm-corrected tests
run experiments.s45_round3_tables                 # Tables S10 and S12 to S15
# 21-23, 30  real flights of RflyMAD (Section S4-A, Tables S4 and S5, Fig. S3): needs $GAAIF_RESULTS/real/feat from method/rfly_extract.py; skipped without it
if [ -d "${GAAIF_RESULTS:-results}/real/feat" ]; then
  for f in 0 1 2 3 4; do
    run experiments.s21_real_flight full $f
    run experiments.s21_real_flight scarce $f GA-AIF,GA-AIF-B,ACVAEGAN-C,GA-AIF-mix,MLP,XGB,RF,TCN,InceptionTime,EDL,TMC,EKNN
    for r in n8 n16; do run experiments.s21_real_flight $r $f GA-AIF,ACVAEGAN-C,GA-AIF-mix,MLP,XGB,RF,TCN; done
  done
  run experiments.s22_real_tables
  run experiments.s23_real_alarms full
  run experiments.s23_real_alarms scarce
  run experiments.s30_real_details      # protocol of the real flights (Table S4)
fi
# 21  hardware-in-the-loop flights of RflyMAD as extra training data (Section S4-A): needs real/feat_hil from
#     method/rfly_extract_ulog.py (archives HIL_Motor_1, HIL_Motor_2, HIL-Sensors, HIL-NoFault); skipped without it
if [ -d "${GAAIF_RESULTS:-results}/real/feat_hil" ]; then
  for f in 0 1 2 3 4; do
    for r in hil hiln16 hiln8 hilonly; do run experiments.s21_real_flight $r $f GA-AIF,ACVAEGAN-C,XGB; done
  done
  run experiments.s22_real_tables hil
fi
# 24  stealthy GPS spoofing on the PX4 records of Finn et al. (Section S4-B, Table S6): needs $GAAIF_RESULTS/finn/feat from method/finn_extract.py
if [ -d "${GAAIF_RESULTS:-results}/finn/feat" ]; then
  for f in 0 1 2 3 4; do run experiments.s24_px4_spoofing $f; done
  run experiments.s24_px4_spoofing table
fi
# 18  Tables S9 and S16; the full table of scripted threats (Table S11) comes from its main_table
run experiments.s18_make_tables quality_table,time_table
run experiments.report_numbers          # numbers of stage 1, printed to its log
sh figures/make_all.sh
echo "done: figures in paper/figs, tables in paper/tab_*.tex"

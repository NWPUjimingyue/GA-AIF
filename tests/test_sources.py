"""The provenance registry covers every file the pipeline writes, and the shipped assets are intact."""
import ast
import hashlib
import pathlib
import re

import pytest

import config
from experiments.sources import SOURCES, source_of

# files written by the run of the pipeline that produced the paper (results directory listing)
PIPELINE_FILES = (
    ["detector.pkl", "ood_stats.pkl", "patches.pkl", "gan_attacker.pkl", "gan_ceiling.pkl", "probe_map.pkl",
     "texture_eval.pkl", "masq_results.pkl", "further/timing.pkl"]
    + [f"data_{s}.pkl" for s in ("train", "probe", "val", "test", "masq", "redteam_train", "redteam_probe",
                                  "train_ext", "probe_ext")]
    + [f"assessor_scarce_{p}{r}.pkl" for p in ("iid", "heldout") for r in ("", "+rt")]
    + ["active_scarce_iid+rt_masq_0.25_0.5.pkl", "active_scarce_iid+rt_test_0.5.pkl", "active_scarce_heldout.pkl"]
    + [f"sweep/iid_n{n}_s{s}.pkl" for n in (1, 2, 3, 6, 12, 24, 48) for s in range(3)]
    + [f"sweep/{k}_s{s}.pkl" for k in ("assessor_iid", "assessor_rt_iid", "rt_iid") for s in range(5)]
    + [f"sweep/{k}_s{s}.pkl" for k in ("heldout_n2", "assessor_heldout", "assessor_rt_heldout", "rt_heldout") for s in range(3)]
    + [f"genq/genq_n{n}_s{s}.pkl" for n in (1, 2, 3, 6) for s in range(3)]
    + [f"further/{p}.pkl" for p in ("kappa", "level", "nmc", "temp", "ckpt", "delay")]
    + [f"sweep/real_{r}_f{f}_{m}.pkl" for r in ("full", "scarce") for f in range(5)
       for m in ("GA-AIF", "ACVAEGAN-C", "GA-AIF-mix", "MLP", "XGB", "RF", "TCN", "InceptionTime")]
    + [f"sweep/real_full_f{f}_{m}.pkl" for f in range(5) for m in ("PatchTST", "TimesNet")]
    + [f"sweep/real_{r}_f{f}_{m}.pkl" for r in ("hil", "hilonly", "hiln8", "hiln16") for f in range(5)
       for m in ("GA-AIF", "ACVAEGAN-C", "XGB")]
    + [f"sweep/real_{r}_f{f}_{m}.pkl" for r in ("n8", "n16") for f in range(5)
       for m in ("GA-AIF", "ACVAEGAN-C", "GA-AIF-mix", "MLP", "XGB", "RF", "TCN")]
    + [f"sweep/px4_f{f}_{m}.pkl" for f in range(5) for m in ("GA-AIF", "ACVAEGAN-C", "MLP", "XGB", "RF", "TCN")]
    + [f"sweep/{k}_{p}_s{s}.pkl" for k in ("belief", "belief_extra", "assessor_b") for p in ("iid", "heldout") for s in range(3)]
    + [f"sweep/belief_active_iid_s{s}_{m}.pkl" for s in range(5) for m in ("AIF", "AIF-RT", "AIF-RT-state", "AIF-B", "AIF-RT-B")]
    + [f"sweep/real_{r}_f{f}_{m}.pkl" for r in ("full", "scarce") for f in range(5)
       for m in ("GA-AIF-B", "GA-AIF-B0", "EDL", "TMC", "EKNN")]
)
STEP_OF = {"detector.pkl": "s01", "patches.pkl": "s02", "data_train.pkl": "s03", "gan_attacker.pkl": "s04",
           "data_masq.pkl": "s06", "data_redteam_probe.pkl": "s07", "sweep/rt_iid_s0.pkl": "s14",
           "sweep/assessor_rt_iid_s0.pkl": "s14", "sweep/assessor_iid_s0.pkl": "s13", "sweep/iid_n2_s0.pkl": "s13",
           "sweep/belief_iid_s0.pkl": "s25", "sweep/assessor_b_iid_s0.pkl": "s25", "sweep/belief_active_iid_s0_AIF-B.pkl": "s26"}


@pytest.mark.parametrize("rel", PIPELINE_FILES)
def test_every_pipeline_file_has_a_source(rel):
    assert source_of(rel) is not None


def test_sources_name_the_right_step():
    for rel, step in STEP_OF.items():
        assert source_of(rel).step == step


def test_every_step_that_writes_data_is_registered():
    steps = {s.step for s in SOURCES}
    for path in sorted((config.ROOT / "experiments").glob("s*.py")):
        tree = ast.parse(path.read_text())
        writes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "save_pickle"]
        if writes:
            assert path.name[:3] in steps, path.name


def test_patterns_do_not_overlap():
    for rel in PIPELINE_FILES:
        assert sum(re.fullmatch(s.pattern, rel) is not None for s in SOURCES) == 1, rel


def test_shipped_assets_match_checksums():
    for line in (config.ASSETS / "SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        data = (config.ASSETS / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == h, name
        assert source_of(name) is not None


def test_no_external_data_is_read():
    """No module downloads data, and only the three extractors read external records (the public RflyMAD and PX4
    logs of Sections S4-A and S4-B); every other module opens only the pickles of the results and assets directories."""
    banned = re.compile(r"urllib|requests\.|wget|curl|np\.loadtxt|pd\.read_|imread|PIL\b|torchvision|tensorflow_datasets")
    for path in list((config.ROOT / "sim").glob("*.py")) + list((config.ROOT / "method").glob("*.py")) + \
            list((config.ROOT / "experiments").glob("*.py")):
        if path.name in ("rfly_extract.py", "rfly_extract_ulog.py", "finn_extract.py"):
            assert not re.search(r"urllib|requests\.|wget|curl", path.read_text())
            continue
        assert not banned.search(path.read_text()), path.name

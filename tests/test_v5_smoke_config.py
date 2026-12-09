"""The v5 self-edit smoke config must be a real 3-fact replay run with Task-1 settings."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V4 = json.load(open(ROOT / "configs/v4/config_c11_replay_smoke.json"))
V5 = json.load(open(ROOT / "configs/v5/config_selfedit_smoke.json"))
SELF_EDIT_KEYS = {"self_edit_max_new_tokens", "self_edit_include_passage", "self_edit_min_chars"}


def test_v5_smoke_is_the_v4_smoke_plus_self_edit_only():
    changed_ok = {"protocol_version", "config_name", "description", "synthetic_mode"}
    extra = set(V5) - set(V4)
    assert extra == SELF_EDIT_KEYS, f"unexpected keys (not read by run_config?): {extra - SELF_EDIT_KEYS}"
    for k in V4:
        if k not in changed_ok:
            assert V5[k] == V4[k], f"{k} differs from the validated v4 smoke config"
    assert V5["protocol_version"] == 5 and V5["synthetic_mode"] == "self_edit"
    assert V5["loop_type"] == "replay"


def test_v5_smoke_points_at_existing_3_fact_pool_and_baseline():
    pool = json.load(open(ROOT / V5["fact_pool_path"]))
    assert len(pool) == 3
    assert (ROOT / V5["baseline_accuracy_path"]).exists()
    base = json.load(open(ROOT / V5["baseline_accuracy_path"]))
    assert all(f["id"] in base for f in pool)

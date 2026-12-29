"""The MI300X TileLang Base freeze (frozen/MI300X_tilelang_base_rev4_2026-12-29.json) must match the tree it pins."""
import json
import subprocess
import sys

from tilebench.llm.v2.manifests import schema as ms
from tilebench.paths import REPO_ROOT

FROZEN = ms.MANIFEST_DIR / "frozen" / "MI300X_tilelang_base_rev4_2026-12-29.json"
B200 = ms.MANIFEST_DIR / "frozen" / "B200_base_rev4_2026-10-07.json"


def test_freeze_matches_the_tree():
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/llm_v2/build_mi300x_tilelang_freeze.py"), "--check"],
                       capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert r.returncode == 0, r.stdout + r.stderr[-3000:]


def _same_where_recorded(a, b):
    """`a` equals `b` on every key `a` records (the other freeze may carry extra descriptive keys)."""
    return a == ({k: b.get(k) for k in a} if isinstance(a, dict) else b)


def test_freeze_protocol_and_scope():
    f, b = json.loads(FROZEN.read_text()), json.loads(B200.read_text())
    p = f["protocol"]
    assert (p["revision"], p["rounds"], p["max_generations_per_round"], p["cases_per_task"], p["adjudicator"]) == \
        (4, 5, 1, 20, "claude-code")
    assert (f["device"], f["dsls"], f["condition"], f["models"]) == ("MI300X", ["tilelang"], "base", ["gpt", "claude"])
    assert f["campaign_size"]["trajectories"] == 90 and f["nominal_generations"] == 450
    assert f["campaign"] != "formal_mi300x_triton_base_rev4_2026-10-09"
    # the parts shared with every device are the B200 ones
    for key in ("checker", "case_sets", "input_kinds", "pricing", "templates_sha256", "transport"):
        assert _same_where_recorded(f[key], b[key]), key
    assert f["contracts_identical_to_b200_freeze"] is True and len(f["contracts"]) == 45
    for key in ("evaluation_sources_sha256", "core_sources_sha256", "worker_timeout_s"):
        assert f["evaluator_fingerprint_policy"][key] == b["evaluator_fingerprint_policy"][key], key
    assert _same_where_recorded(b["skills"]["reference/tilelang@0.1.11"], f["skills"]["reference/tilelang@0.1.11"])
    assert f["calibration_profile"]["status"] == "frozen" and f["scoring_table"]["status_counts"] == {"ok": 900}
    assert f["torch_baseline"]["cases_matched"] == 900
    g = f["generators"]
    assert (g["gpt"]["model_id"], g["gpt"]["reasoning_effort"], g["gpt"]["api_key_env"]) == ("gpt-6.1-sol", "xhigh", "OPENAI_API_KEY")
    assert (g["claude"]["model_id"], g["claude"]["output_effort"], g["claude"]["thinking"], g["claude"]["max_output_tokens"]) == \
        ("claude-opus-5-5", "xhigh", {"type": "adaptive"}, 128000)

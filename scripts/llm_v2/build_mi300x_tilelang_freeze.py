"""Build the MI300X TileLang Base campaign freeze (protocol revision 4) from the tree.

    python scripts/llm_v2/build_mi300x_tilelang_freeze.py            # write manifests/frozen/MI300X_tilelang_base_rev4_2026-12-29.json
    python scripts/llm_v2/build_mi300x_tilelang_freeze.py --check    # rebuild in memory and compare (tests/llm_v2/test_frozen_mi300x_tilelang.py)

Same structure as frozen/B200_base_rev4_2026-10-07.json (schema tilebench-llm-v2-frozen-study/2) for the MI300X /
TileLang track. The protocol, tasks, cases, contracts, checker, MI300X calibration, scoring table, torch baseline and
Device Context are the ones frozen for formal_mi300x_triton_base_rev4_2026-10-09; `shared_manifest_delta` lists what
differs. `open_owner_decisions` holds the launch confirmation; it is recorded by re-running with --decided ID=record
(never edited by hand)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tilebench.llm.v2.evaluation import fingerprint as fpm  # noqa: E402
from tilebench.llm.v2.evaluation.worker import SUITE_STOP_STATUSES  # noqa: E402
from tilebench.llm.v2.manifests import schema as ms  # noqa: E402
from tilebench.llm.v2.metrics import baselines, cost  # noqa: E402
from tilebench.llm.v2.metrics import empirical as E  # noqa: E402
from tilebench.llm.v2.orchestration.campaign import protocol_identity  # noqa: E402
from tilebench.llm.v2.prompts.renderer import templates_sha256  # noqa: E402
from tilebench.llm.v2.skills.loader import load_manifest  # noqa: E402
from tilebench.llm.v2.tasks import representative  # noqa: E402

DEVICE, DSL = "MI300X", "tilelang"
OUT = ms.MANIFEST_DIR / "frozen" / "MI300X_tilelang_base_rev4_2026-12-29.json"
SCORING_TABLE = REPO / "artifacts/llm_v2/scoring/MI300X/scoring_table_MI300X_rev4_casesets_2026-10-09.json"
PATCH = REPO / "patches/tilelang-0.1.11-rocm-xf32-mfma.patch"
CAMPAIGN = "formal_mi300x_tilelang_base_rev4_2026-12-29"
B200_FREEZE = ms.MANIFEST_DIR / "frozen" / "B200_base_rev4_2026-10-07.json"

SHARED_MANIFEST_DELTA = {
    "study.yaml": ["support_matrix.MI300X.dsls: [triton] -> [triton, tilelang]"],
    "models.yaml": ["roles.generator.claude.api_key_env: CLAUDE_API_KEY -> AMSC_TOKEN (route only; model, effort, thinking and "
                    "max_output_tokens unchanged)"],
    "calibration.yaml": ["devices.MI300X: none -> MI300X-20261009T060617Z-eccfca2c (inherited from exp/llm-mi300x, frozen 2026-10-09)"],
    "note": ("every other entry is unchanged; tests/llm_v2/test_frozen_rev4.py checks the B200 freeze with exactly these entries "
             "reverted. skill_transfer.tilelang stays [B200, GH200]: this track is Base only."),
}
CLAUDE_ROUTE = {
    "base_url": "https://mag.genesis.americansciencecloud.org", "auth": "bearer (AMSC_TOKEN)",
    "custom_headers": {"X-AmSC-MAG-Provider": "google"}, "limits": {"concurrent_requests": 20, "requests_per_minute": 120},
    "set_by": "study owner, 2026-12-29: AmSC gateway; provider google instead of amazon (the project holds no amazon allocation, "
              "HTTP 403 amsc_provider_alloc_required); set only in the environment of the LLM commands",
    "backend": "vertex_ai/claude-opus-5-5, location global; responses echo the model as claude-opus-5-5@google",
    "checked_2026-12-29": {
        "settings": "max_tokens 128000 accepted (the gateway's cap for the model is 128000; a request for 300 stopped at 300); effort reaches "
                    "Vertex (an invalid value is rejected there with the allowed list)",
        "prompt_integrity": "2d_conv fp16 initial prompt: 29218 input tokens billed = 29218 by Anthropic's own count_tokens, i.e. the "
                            "gateway's optional prompt compression (model info: amsc_default_compression) is not applied",
        "prompt_caching": "the gateway injects cache_control on the system and last message: usage reports the prompt as cache write / read "
                          "tokens (priced by api_pricing.yaml); the prompt text is unchanged"}}
OPEN = [{"id": "L1", "decision": "start the formal campaign (450 generation rounds; Claude through AmSC, GPT direct)",
         "blocks": "owner sign-off before `schedule --run-type formal`"}]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _contract(op: str) -> dict:
    d = REPO / "tilebench/llm/v2/contracts/data" / op
    return {"contract_md": _sha(d / "contract.md"), "evaluator_rules_json": _sha(d / "evaluator_rules.json"),
            "audit_json": _sha(d / "audit.json")}


def build(decided: dict | None = None) -> dict:
    study, models, folds, modes = ms.load_study(), ms.load_models(), ms.load_folds(), ms.load_arithmetic_modes()
    b200, cs, man = json.loads(B200_FREEZE.read_text()), ms.load_case_sets(), load_manifest()
    chosen = representative.selected()
    ops = sorted(chosen)
    skills = {}
    device_ver = study["device_snapshots"].get(DEVICE) or max(man["device"][DEVICE])    # one registered snapshot (2026-10-05)
    for kind, key, ver in (("reference", DSL, study["dsls"][DSL]["reference_version"]),
                           ("device", DEVICE, device_ver)):
        e = man[kind][key][ver]
        skills[f"{kind}/{key}@{ver}"] = {k: e.get(k) for k in ("asset_manifest", "permission", "sendable_to", "sha256_raw",
                                                               "sha256_injected", "status", "chars", "license")}
    skills["optimization"] = "none (Base)"
    entry, table = E.device_entry(DEVICE), json.loads(SCORING_TABLE.read_text())
    profile = E.load_profile(entry)
    bl_path = REPO / study["torch_baselines"][DEVICE]
    bl = baselines.load(bl_path)
    g, rounds = models["roles"]["generator"], study["trajectory"]["rounds"]
    n_cases = sum(len(cs["operators"][op]["cases"]) for op in ops)
    open_decisions = [o for o in OPEN if o["id"] not in (decided or {})]
    ready = not open_decisions and table["status_counts"] == {"ok": n_cases} and entry.get("status") == "frozen"
    contracts = {op: _contract(op) for op in ops}
    return {
        "schema": "tilebench-llm-v2-frozen-study/2",
        "device": DEVICE, "dsls": [DSL], "condition": "base", "models": ["gpt", "claude"], "campaign": CAMPAIGN,
        "S_llm": "S_llm-rev4-20case-2026-10-07 (protocol revision 4) + the MI300X additions of exp/llm-mi300x + "
                 "shared_manifest_delta; campaign runs from exp/llm-mi300x-tilelang",
        "shared_manifest_delta": SHARED_MANIFEST_DELTA,
        "protocol": {**protocol_identity(study), "study_yaml_sha256": _sha(ms.MANIFEST_DIR / "study.yaml"),
                     "task_unit_spec": study.get("task_unit")},
        "study_config_hash": ms.study_config_hash(study, models, folds, modes),
        "manifests": {p.name: _sha(p) for p in sorted(ms.MANIFEST_DIR.glob("*.yaml"))},
        "case_sets": {"sha256": _sha(ms.MANIFEST_DIR / "case_sets.yaml"),
                      "case_set_ids": {op: cs["operators"][op]["case_set_id"] for op in ops}},
        "representative_dtypes": {"mapping": chosen, "tasks_per_dsl": len(ops)},
        "campaign_size": {"operators": len(ops), "cases_per_task": 20, "cases": n_cases, "models": 2, "trajectories": len(ops) * 2,
                          "rounds_per_trajectory": rounds, "generations_per_round": study["trajectory"]["max_generations_per_round"],
                          "generation_rounds": len(ops) * 2 * rounds},
        "checker": fpm.checker_fingerprint(),
        "input_kinds": {"file": "tilebench/llm/v2/manifests/input_kinds.yaml", "sha256": _sha(ms.MANIFEST_DIR / "input_kinds.yaml")},
        "contracts": contracts, "contracts_identical_to_b200_freeze": contracts == {op: {k: c[k] for k in contracts[op]} for op, c in b200["contracts"].items()},
        "skills": skills,
        "evaluator_fingerprint_policy": {
            "evaluation_sources_sha256": fpm._sources_sha256(fpm.V2_ROOT, fpm.EVALUATION_SOURCES),
            "core_sources_sha256": fpm._sources_sha256(fpm.CORE_ROOT, fpm.CORE_SOURCES),
            "timing_adapter": study["support_matrix"][DEVICE]["timing_adapter"], "isolation_backend": "bwrap",
            "worker_timeout_s": study["evaluation"]["worker_timeout_s"],
            "suite": {"cases_per_candidate": 20, "round_latency": "geometric_mean_of_case_means", "round_validity": "all_cases_valid",
                      "stop_suite_on": list(SUITE_STOP_STATUSES)},
            "timing": {"warmup": study["timing"]["warmup"], "repeat": study["timing"]["repeat"], "mode": "eager (no graph on ROCm)"},
            "rule": "a formal resume refuses any evaluator-fingerprint difference (job, rules, checker, evaluation and core sources, "
                    "worker timeout, isolation backend, environment incl. the applied TileLang patch)"},
        "tilelang_patch": {"file": str(PATCH.relative_to(REPO)), "sha256": _sha(PATCH), "applies_to": "tilelang==0.1.11",
                           "why": "fp32 GEMM on CDNA3 uses the XF32 Matrix Core path, as Triton does; recorded in every evaluator "
                                  "fingerprint (environment.tilelang_patches)"},
        "calibration_profile": {"calibration_id": profile.get("calibration_id"), "path": entry.get("profile"),
                                "file_sha256": entry.get("sha256"), "status": entry.get("status")},
        "scoring_binding": E.scoring_binding(DEVICE),
        "scoring_table": {"path": str(SCORING_TABLE.relative_to(REPO)), "scoring_sha256": table["scoring_sha256"],
                          "status_counts": table["status_counts"]},
        "torch_baseline": {"path": str(bl_path.relative_to(REPO)), "sha256": bl["sha256"],
                           "cases_matched": sum(1 for op in ops for v in bl["operators"][op]["cases"].values() if "torch_ms" in v)},
        "generators": {m: {k: g[m].get(k) for k in ("provider", "model_id", "reasoning_effort", "output_effort", "thinking",
                                                    "max_output_tokens", "api_key_env", "status")} for m in ("gpt", "claude")},
        "claude_route": CLAUDE_ROUTE,
        "folds": b200["folds"], "arithmetic_modes": {"revision": modes.get("revision"), "sha256": E.modes_sha256(), "status": modes.get("status")},
        "pricing": {"file": "tilebench/llm/v2/manifests/api_pricing.yaml", "pricing_snapshot_sha256": cost.pricing_sha256()},
        "transport": models.get("transport"),
        "templates_sha256": templates_sha256(),
        "excluded_campaigns_sha256": _sha(ms.MANIFEST_DIR / "excluded_campaigns.yaml"),
        "compliance_review": b200["compliance_review"],
        "scheduling_policy": {**b200["scheduling_policy"], "process_layout": "one `schedule` process for both models "
                                                                             "(--models gpt claude --dsls tilelang)"},
        "campaign_environment": "rented 1x MI300X VF (gfx942); container rocm/dev-ubuntu-24.04:7.14.0-full (ROCm 7.14.0 user space, "
                                "host driver amdgpu 31.60) + bubblewrap 0.9.0; Python 3.12.14, torch 2.10.0+rocm7.1 (HIP 7.1.25424), "
                                "triton 3.6.0, tilelang 0.1.11 patched, apache-tvm-ffi 0.1.11, openai 2.37.0, anthropic 0.103.1",
        "nominal_generations": len(ops) * 2 * rounds,
        "freeze_status": "frozen" if ready else "prepared",
        "open_owner_decisions": open_decisions, "decided": decided or {},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--decided", nargs="*", default=[], help="ID=record pairs of owner decisions (e.g. L1='owner, 2026-12-30')")
    a = ap.parse_args(argv)
    if a.check:
        prev = json.loads(OUT.read_text())
        body = json.loads(json.dumps(build(prev.get("decided") or {})))
        diff = sorted(k for k in set(prev) | set(body) if prev.get(k) != body.get(k))
        print("MI300X TileLang freeze", f"DIFFERS from the tree: {diff}" if diff else "matches the tree")
        return 1 if diff else 0
    body = build(dict(x.split("=", 1) for x in a.decided))
    OUT.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT.relative_to(REPO)}: freeze_status={body['freeze_status']}, tasks={body['representative_dtypes']['tasks_per_dsl']}, "
          f"open={[o['id'] for o in body['open_owner_decisions']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

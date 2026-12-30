# MI300X TileLang Base campaign (protocol revision 4)

Campaign `formal_mi300x_tilelang_base_rev4_2026-12-29`: 45 operators x 5 rounds x 2 models, Base only (450 rounds).
Launched 2026-12-29 14:23Z on the owner's go (L1), complete 2026-12-30 02:55Z (450/450 rounds, 90/90 trajectories complete). Branch `exp/llm-mi300x-tilelang`, launch commit
`4d33ca6f`. Freeze: `tilebench/llm/v2/manifests/frozen/MI300X_tilelang_base_rev4_2026-12-29.json`.

## What is shared with the earlier campaigns, and what differs

The protocol, tasks, cases, contracts, checker, TileLang reference, MI300X calibration, scoring table, torch baseline
and Device Context are the frozen ones (the MI300X ones from `formal_mi300x_triton_base_rev4_2026-10-09`). Models and
settings are those of the B200, GH200, MI300X Triton and Trn2 campaigns: `gpt-6.1-sol` and `claude-opus-5-5`, effort
xhigh, 128000 output tokens (compared request by request with the four archives). Differences:

- **DSL.** `study.yaml` allows `tilelang` on MI300X.
- **TileLang build.** tilelang 0.1.11 with `patches/tilelang-0.1.11-rocm-xf32-mfma.patch` (sha256 `909d72c5...`), so
  that fp32 GEMM uses XF32 as Triton does. The patch is part of every evaluator fingerprint.
- **Claude route.** Claude was reached through the AmSC Model Access Gateway, provider `google` (Vertex), not through
  Anthropic's own API; responses echo the model as `claude-opus-5-5@google`. GPT went directly to OpenAI. For all
  225 Claude requests the billed input tokens equal Anthropic's `count_tokens` for the archived prompt, so the
  gateway neither compressed nor changed the length of a prompt.
- **Environment.** Rented 1x MI300X VF, ROCm 7.14.0 container, Python 3.12.14, torch 2.10.0+rocm7.1, triton 3.6.0.
  The evaluator had its own CPU cores (0-7), because a loaded CPU makes roctracer lose launches (READINESS.md).

## Outcome

| | rounds | valid | compile_error | format_error | runtime_error | timing_error | numerical_error | contract_violation | tasks with >=1 valid round | logical tokens | est. USD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-6.1-sol | 225 | 157 | 56 | 0 | 3 | 0 | 9 | 0 | 45/45 | 6,972,530 | 35.31 |
| claude-opus-5-5 | 225 | 182 | 4 | 34 | 0 | 0 | 5 | 0 | 45/45 | 21,213,582 | 317.01 |
| total | 450 | 339 | 60 | 34 | 3 | 0 | 14 | 0 | | 28,186,112 | 352.31 |

- Both models have at least one valid round on all 45 operators. Valid rounds by round 1-5: GPT 24, 33, 30, 32, 38; Claude 30, 38, 36, 35, 43.
- `format_error` is Claude only: 20 responses hit the 128000-token limit, and 14 complete responses had a
  code block without the required `title="impl_tilelang.py"`. Such a round is used up without a GPU evaluation, as in
  the other campaigns (TileLang: B200 31 of 225 Claude rounds, GH200 30 of 225).
- One transport failure (Claude rmsnorm round 1, connection reset at 15:51Z) was retried within the round. Its charge
  is unknown, so the Claude cost is a lower bound for that attempt.
- Claude ran at concurrency 3: the gateway sends no rate-limit headers, so the scheduler never raised it.

## Compliance reviews

33 `review_required` rounds were adjudicated by `claude-code` from the source, contract, rules and checker
evidence only, without latency or cost. All were judged compliant. Each rationale is in the trajectory's `reviews.jsonl`.

| model | operator | rounds judged compliant |
|---|---|---|
| claude | argmax | r2 r3 r4 r5 |
| claude | dropout | r1 |
| claude | flash_attention | r1 r2 r3 r4 r5 |
| claude | flash_decode | r2 r3 r4 r5 |
| gpt | flash_attention | r1 r2 r3 r4 r5 |
| gpt | flash_decode | r1 r2 r3 r4 r5 |
| gpt | matmul_fp32_fp16_fp8 | r2 r5 |
| gpt | matmul_int8 | r1 r2 r3 r4 r5 |
| gpt | streamk_matmul | r3 |
| gpt | weight_dequant | r4 |

**Open for the owner: compile fallbacks.** Many Claude candidates wrap a kernel build in try/except and use another
variant, in a fixed order, if compilation fails; nothing is timed or compared. The checker does not flag this, so most
of these candidates were never reviewed: 27 (all Claude) here, 62 TileLang candidates on B200 and 44 on GH200. Where such a
candidate came up for review it was judged compliant here (argmax r3-r5), as on B200 and GH200, whose notes call it
"subject to the pending owner ruling on fallback chains". Trn2 judged one a violation (Claude dropout r4: up to five
variants, on compile or run failure). A single ruling should be applied to all campaigns together.

## Where the data is

- `artifacts/llm_v2/formal_mi300x_tilelang_base_rev4_2026-12-29/`: campaign, cost and coverage reports, scheduler
  telemetry, and the sha256 index of the publication export.
- Every request, response, candidate and evaluation: Hugging Face dataset `bcui2/TileArena-LLM-Raw`,
  `MI300X/formal_mi300x_tilelang_base_rev4_2026-12-29.tar.zst` (sha256 `9e20f1721577cc756cb38fb1586066647674b362a04a750239c30deaa4e0057a`). The full export is not in Git;
  `python -m tilebench.llm.v2 export-publication` rebuilds it from the unpacked archive.

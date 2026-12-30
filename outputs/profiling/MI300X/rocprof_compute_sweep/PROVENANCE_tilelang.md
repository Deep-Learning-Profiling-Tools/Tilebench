# MI300X ROCm Compute Profiler reports for TileLang: provenance

The Triton reports are described in `PROVENANCE.md` and `report_manifest.json`; nothing of them changed. `sweep_log.json`,
`kernel_counts.json` and `ncu_catalogue.json` now hold the records of both backends.

- **Method.** Same as for Triton: rocprof-compute 3.7.0 (git 418cd5f) with ROCm 7.14.0, 13 counter passes plus roofline, and a
  separate PC-sampling pass. Every pair is one `impl.run()` of the sweep-max case with the formal MI300X autotune winner.
- **Software.** TileLang 0.1.11 with `patches/tilelang-0.1.11-rocm-xf32-mfma.patch`, torch 2.10.0+rocm7.1; hashes in `provenance_tilelang.json`.
- **Coverage.** 109/109 valid pairs: 107 profiled on 2026-12-29, 2 replaced on 2026-12-30 (below). matmul_fp32_fp16_fp8 / fp8_e4m3fn is excluded, as for Triton (unsupported on MI300X).
- **Source.** ab2236d7, f291ea0d, ffe78fff on `exp/mi300x-tilelang`; they differ only in `results/MI300X/csv`. The 2 replaced pairs: 14cc4bc6.
- **Reports.** Hugging Face dataset `bcui2/NCU_report`, folder `AMD_MI300X/<op>/tilelang_<dtype>/`, revision `cdde0e7d5f4d4d9734682e7f67b351ce802ecc74`.
  `report_manifest_tilelang.json` lists the source, the winner and a content hash for every pair.

## Replaced reports (2026-12-30): bitonic_sort fp16 and fp32

- **Problem.** The untuned `pad_kernel` read `_DEFAULT_CONFIG`, so the replayed winner also changed the pad launch: fp16 BLOCK 512
  and fp32 BLOCK 4096, both with 256 threads. The benchmark pads with BLOCK 1024 and 128 threads. This is 1 of 301 launches and
  0.2% to 0.3% of the kernel time. The Triton version had the same defect and was fixed on 2026-10-04 (`PROVENANCE.md`).
- **Fix.** 14cc4bc6: `pad_kernel` uses the fixed `_PAD_BLOCK` / `_PAD_THREADS`. The benchmark path launches the same 301 kernels as
  before, so the CSVs stay valid.
- **Verification** (`rerun_verification_tilelang_2026-12-30.txt`).
  - Replay and benchmark path now have the same config and kernel source for all 301 launches.
  - In all 13 counter passes the pad runs 16384 workgroups of 128, and the 300 step launches have the geometry and registers of the
    old reports.
  - On Hugging Face only the 2 pair folders, `sweep_log.json` and `coverage_tilelang.json` changed.
- **fp16 was captured twice.** In the first capture the PC-sampling pass was disturbed: 9495 samples and 13.8 ms of GPU busy time,
  against 6139 to 7368 samples and 10.1 to 11.1 ms in five repeats of that pass. The kernels were correct. The whole pair was
  captured again with the same procedure (6187 samples, 10.2 ms), and only that capture was published.
- **Superseded versions.** Hugging Face revision 6adf2f7b; hashes under `supersedes` in `report_manifest_tilelang.json`.

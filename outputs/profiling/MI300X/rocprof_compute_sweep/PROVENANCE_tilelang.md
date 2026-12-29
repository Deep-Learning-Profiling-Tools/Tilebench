# MI300X ROCm Compute Profiler reports for TileLang: provenance

The Triton reports are described in `PROVENANCE.md` and `report_manifest.json`; nothing of them changed. `sweep_log.json`,
`kernel_counts.json` and `ncu_catalogue.json` now hold the records of both backends.

- **Method.** Same as for Triton: rocprof-compute 3.7.0 (git 418cd5f) with ROCm 7.14.0, 13 counter passes plus roofline, and a
  separate PC-sampling pass. Every pair is one `impl.run()` of the sweep-max case with the formal MI300X autotune winner.
- **Software.** TileLang 0.1.11 with `patches/tilelang-0.1.11-rocm-xf32-mfma.patch`, torch 2.10.0+rocm7.1; hashes in `provenance_tilelang.json`.
- **Coverage.** 109/109 valid pairs on 2026-12-29. matmul_fp32_fp16_fp8 / fp8_e4m3fn is excluded, as for Triton (unsupported on MI300X).
- **Source.** ab2236d7, f291ea0d, ffe78fff on `exp/mi300x-tilelang`; they differ only in `results/MI300X/csv`.
- **Reports.** Hugging Face dataset `bcui2/NCU_report`, folder `AMD_MI300X/<op>/tilelang_<dtype>/`, revision `6adf2f7b56c1274cab2733a6a12616f2c0ebafef`.
  `report_manifest_tilelang.json` lists the source, the winner and a content hash for every pair.

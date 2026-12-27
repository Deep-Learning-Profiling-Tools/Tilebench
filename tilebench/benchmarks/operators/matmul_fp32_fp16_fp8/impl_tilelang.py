import torch
import tilelang
import tilelang.language as T
from tilelang.autotuner import set_autotune_inputs

from tilebench.hardware import detect_arch, supports_tmem

# TileLang has no tfloat32 GEMM on ROCm. On CDNA3 "float32" runs XF32, the TF32 counterpart, with
# patches/tilelang-0.1.11-rocm-xf32-mfma.patch applied (the stock 0.1.11 cannot compile it).
_FP32_GEMM_DTYPE = "float32" if detect_arch() == "cdna3" else T.tfloat32

_DEFAULT_CONFIGS = {
    torch.float32: {
        "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8, "threads": 128, "num_stages": 3,
    },
    torch.float16: {
        "BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8, "threads": 128, "num_stages": 3,
    },
    torch.float8_e4m3fn: {
        "BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8, "threads": 128, "num_stages": 3,
    },
    torch.float8_e5m2: {
        "BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8, "threads": 128, "num_stages": 3,
    },
}

_last_autotune_config: dict = {}

_HANG = frozenset({
    (128, 128, 32, 128, 3),
    (128, 128, 32, 128, 4),
    (128, 128, 32, 256, 3),
    (256, 128, 64, 128, 3),
})


def matmul_configs():
    def runtime_timeout_prone(bm, bn, bk, nt, ns):
        return (bm, bn, bk, nt, ns) in _HANG

    BLOCK_SIZE_M = [128, 256]
    BLOCK_SIZE_N = [128, 256]
    BLOCK_SIZE_K = [64, 128]
    GROUP_SIZE_M = [8]
    threads = [128, 256]
    stages = [3]
    return [
        dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
             GROUP_SIZE_M=gs, threads=nt, num_stages=ns)
        for bm in BLOCK_SIZE_M
        for bn in BLOCK_SIZE_N
        for bk in BLOCK_SIZE_K
        for gs in GROUP_SIZE_M
        for nt in threads
        for ns in stages
        if not runtime_timeout_prone(bm, bn, bk, nt, ns)
    ] + [
        dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=bk,
             GROUP_SIZE_M=8, threads=nt, num_stages=ns)
        for bk, ns in [(64, 2), (32, 3), (32, 4)]
        for nt in threads
        if not runtime_timeout_prone(128, 128, bk, nt, ns)
    ]

if supports_tmem():
    @tilelang.autotune(configs=matmul_configs(), warmup=1, rep=3, timeout=60)
    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )

    def matmul_kernel(
        a, b, c, dtype,
        BLOCK_SIZE_M: int = 128,
        BLOCK_SIZE_N: int = 128,
        BLOCK_SIZE_K: int = 32,
        GROUP_SIZE_M: int = 8,
        threads: int = 256,
        num_stages: int = 3,
    ):
        M, K, N = T.const("M, K, N")

        a: T.Tensor((M, K), dtype)
        b: T.Tensor((K, N), dtype)
        c: T.Tensor((M, N), dtype)

        with T.Kernel(T.ceildiv(M, BLOCK_SIZE_M),
                      T.ceildiv(N, BLOCK_SIZE_N), threads=threads) as (pid_m, pid_n):
            T.use_swizzle(panel_size=GROUP_SIZE_M, enable = True)
            start_m = pid_m * BLOCK_SIZE_M
            start_n = pid_n * BLOCK_SIZE_N
            a_tile = T.alloc_shared((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype)
            b_tile = T.alloc_shared((BLOCK_SIZE_K, BLOCK_SIZE_N), dtype)
            acc = T.alloc_fragment((BLOCK_SIZE_M, BLOCK_SIZE_N), "float32")
            use_tmem = dtype != T.tfloat32
            if use_tmem:
                acc_tmem = T.alloc_tmem((BLOCK_SIZE_M, BLOCK_SIZE_N), "float32")
                mbar = T.alloc_barrier(1)
            else:
                T.clear(acc)
            for k in T.Pipelined(T.ceildiv(K, BLOCK_SIZE_K), num_stages=num_stages):
                T.copy(a[start_m, k * BLOCK_SIZE_K], a_tile)
                T.copy(b[k * BLOCK_SIZE_K, start_n], b_tile)
                if use_tmem:
                    T.gemm(a_tile, b_tile, acc_tmem, mbar=mbar, clear_accum=k == 0)
                else:
                    T.gemm(a_tile, b_tile, acc)

            if use_tmem:
                T.copy(acc_tmem, acc)
            T.copy(acc, c[start_m, start_n])
else:
    # Hopper (sm_90) and any other architecture without tensor memory: every
    # dtype accumulates in a register fragment, as the tf32 path above does.
    @tilelang.autotune(configs=matmul_configs(), warmup=1, rep=3, timeout=60)
    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )

    def matmul_kernel(
        a, b, c, dtype,
        BLOCK_SIZE_M: int = 128,
        BLOCK_SIZE_N: int = 128,
        BLOCK_SIZE_K: int = 32,
        GROUP_SIZE_M: int = 8,
        threads: int = 256,
        num_stages: int = 3,
    ):
        M, K, N = T.const("M, K, N")

        a: T.Tensor((M, K), dtype)
        b: T.Tensor((K, N), dtype)
        c: T.Tensor((M, N), dtype)

        with T.Kernel(T.ceildiv(M, BLOCK_SIZE_M),
                      T.ceildiv(N, BLOCK_SIZE_N), threads=threads) as (pid_m, pid_n):
            T.use_swizzle(panel_size=GROUP_SIZE_M, enable = True)
            start_m = pid_m * BLOCK_SIZE_M
            start_n = pid_n * BLOCK_SIZE_N
            a_tile = T.alloc_shared((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype)
            b_tile = T.alloc_shared((BLOCK_SIZE_K, BLOCK_SIZE_N), dtype)
            acc = T.alloc_fragment((BLOCK_SIZE_M, BLOCK_SIZE_N), "float32")
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(K, BLOCK_SIZE_K), num_stages=num_stages):
                T.copy(a[start_m, k * BLOCK_SIZE_K], a_tile)
                T.copy(b[k * BLOCK_SIZE_K, start_n], b_tile)
                T.gemm(a_tile, b_tile, acc)

            T.copy(acc, c[start_m, start_n])


def run(a: torch.Tensor, b: torch.Tensor, block_size: int = None,
        autotune: bool = False) -> torch.Tensor:
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"

    a = a.contiguous()
    b = b.contiguous()
    M, _ = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    dtype = _FP32_GEMM_DTYPE if a.dtype == torch.float32 else str(a.dtype).removeprefix("torch.")

    if autotune:
        with set_autotune_inputs(a, b, c):
            tuned_kernel = matmul_kernel.compile(a, b, c, dtype=dtype)
        _last_autotune_config.clear()
        _last_autotune_config.update(dict(tuned_kernel.config or {}))
        tuned_kernel(a, b, c)
    else:
        _last_autotune_config.clear()
        if a.dtype not in _DEFAULT_CONFIGS:
            raise ValueError(f"No default config for dtype {a.dtype}")
        cfg = _DEFAULT_CONFIGS[a.dtype]
        matmul_kernel(
            a, b, c,
            dtype=dtype,
            BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
            GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
            threads=cfg["threads"],
            num_stages=cfg["num_stages"],
        )

    return c


def get_last_config() -> dict | None:
    return dict(_last_autotune_config) if _last_autotune_config else None

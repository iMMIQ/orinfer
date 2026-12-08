"""HC prefill uses reusable BF16 operands with explicit FP16 rounding.

Norm retains its FP32 inverse RMS. The up/mix epilogue reconstructs the exact
FP16 normalized operand from the rounded residual and stored inverse RMS;
this avoids materializing both FP16 and BF16 copies of the full activation.
BF16 projection inputs preserve the same Tensor Core accumulation traversal.
"""

import tilelang
import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.half_math import SOURCE as HALF_MATH, stream_sigmoid


_BF16_STORE_SOURCE = r"""
__device__ __forceinline__ void hc_store_bf16_from_f32(void* dst, float fv) {
    unsigned short hb;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hb) : "f"(fv));
    *reinterpret_cast<unsigned short*>(dst) = hb;
}
"""


@orin_jit
def hc_up_mix_packet_padded(
    M: int,
    H: int = 2560,
    rank: int = 320,
    *,
    block_m: int = 64,
    stages: int = 2,
    threads: int = 128,
):
    """Vectorized padded-input HC up/mix for packet arenas (capacity=M).

    Workspace buffers A and Normed are allocated for full capacity M rows; inactive
    rows beyond actual_rows are safe to read in vectorized cp.async loads while Out
    writes are strictly predicated on actual_rows.
    """
    if (
        not 1 <= M <= 4096
        or H not in (2048, 2560)
        or rank not in (256, 320)
        or block_m not in (16, 32, 64, 128)
        or threads not in (128, 256)
    ):
        raise ValueError("Invalid padded Flash packet HC geometry")
    cap = M
    actual_rows = row_count(M, True)
    BM, BN = block_m, 32
    warps = threads // 32

    @T.prim_func
    def hc_packet_up_mix_padded(
        A: T.Tensor((cap, rank), T.float16),
        W: T.Tensor((4 * H, rank), T.bfloat16),
        Normed: T.Tensor((cap, 4, H), T.float16),
        Out: T.Tensor((actual_rows, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(actual_rows, BM), H // BN, threads=threads) as (by, bx):
            T.use_swizzle(panel_size=8)
            T.import_source(HALF_MATH)
            a_f16 = T.alloc_shared((BM, 64), T.float16)
            a = T.alloc_shared((BM, 64), T.bfloat16)
            w = T.alloc_shared((4 * BN, 64), T.bfloat16)
            acc = T.alloc_fragment((BM, 4 * BN), T.float32)
            rounded = T.alloc_shared((BM, 4 * BN), T.float16)
            total = T.alloc_fragment((BM, BN), T.float32)
            T.annotate_layout(
                {
                    total: tilelang.Fragment(
                        (BM, BN),
                        forward_thread_fn=lambda i, j: (i % warps) * 32 + j,
                        forward_index_fn=lambda i, j: i // warps,
                    )
                }
            )
            T.clear(acc)
            for kg in T.Pipelined(rank // 64, num_stages=stages):
                T.copy(A[by * BM, kg * 64], a_f16)
                for b in T.unroll(4):
                    T.copy(W[b * H + bx * BN, kg * 64], w[b * BN : (b + 1) * BN, :])
                for i, j in T.Parallel(BM, 64):
                    a[i, j] = T.cast(a_f16[i, j], T.bfloat16)
                T.gemm(a, w, acc, transpose_B=True)
            T.copy(acc, rounded)
            T.clear(total)
            for branch in T.serial(4):
                for i, j in T.Parallel(BM, BN):
                    normed = Normed[by * BM + i, branch, bx * BN + j]
                    gate = stream_sigmoid(T.cast(rounded[i, branch * BN + j], T.float32), "float16")
                    product = T.cast(T.cast(gate, T.float32) * T.cast(normed, T.float32), T.float16)
                    total[i, j] += T.cast(product, T.float32)
            for i, j in T.Parallel(BM, BN):
                if by * BM + i < actual_rows:
                    Out[by * BM + i, bx * BN + j] = total[i, j] / 4

    return hc_packet_up_mix_padded

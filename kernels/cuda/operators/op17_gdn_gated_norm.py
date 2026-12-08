"""GDN ordinary per-value-head RMSNorm then SiLU gate; SM87 TileLang.

X[M,48,128] FP16/FP32, Z same shape FP16, shared ordinary W[128]
FP16, Y same shape FP16. All arrays contiguous, nonaliasing; eps=1e-6.
FP32 arithmetic throughout; only the final output is rounded to FP16.
"""

import tilelang.language as T

HEADS, WIDTH = 48, 128


@T.macro
def gated_norm_epilogue(x, z, weight, rstd, gate="silu"):
    """Fusion expression after the owner CTA computes full-head FP32 rstd.

    rstd=rsqrt(sum(x.float()**2)/128 + 1e-6). Do not round recurrent
    output/norm/gate intermediates; this expression explicitly rounds Y.
    """
    xf = T.cast(x, T.float32)
    zf = T.cast(z, T.float32)
    wf = T.cast(weight, T.float32)
    sigmoid = 1.0 / (1.0 + T.exp(-zf))
    gated = sigmoid if gate == "sigmoid" else (zf * sigmoid)
    return T.cast(((xf * rstd) * wf) * gated, T.float16)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 tiled BF16 post-mix with FP32 accumulation."""

import tilelang
import tilelang.language as T


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def tiled_post(comb, residual, post, layer_input, output, hc: int, hidden: int):
    n = T.dynamic("num_tokens")
    tile = 1024
    comb: T.Tensor((n, hc, hc), T.float32)
    residual: T.Tensor((n, hc, hidden), T.bfloat16)
    post: T.Tensor((n, hc), T.float32)
    layer_input: T.Tensor((n, hidden), T.bfloat16)
    output: T.Tensor((n, hc, hidden), T.bfloat16)
    with T.Kernel(n, hidden // tile, threads=128) as (row, part):
        r_shared = T.alloc_shared((hc, tile), T.bfloat16)
        x_shared = T.alloc_shared(tile, T.bfloat16)
        r = T.alloc_fragment((hc, tile), T.float32)
        x = T.alloc_fragment(tile, T.float32)
        out = T.alloc_fragment((hc, tile), T.float32)
        a = T.alloc_fragment((hc, hc), T.float32)
        c = T.alloc_fragment(hc, T.float32)
        T.pdl_sync()
        T.copy(comb[row, 0, 0], a)
        T.copy(post[row, 0], c)
        T.copy(residual[row, 0, part * tile], r_shared)
        T.copy(layer_input[row, part * tile], x_shared)
        T.copy(r_shared, r)
        T.copy(x_shared, x)
        for j, k in T.Parallel(hc, tile):
            out[j, k] = c[j] * x[k]
            for i in T.vectorized(hc):
                out[j, k] += a[i, j] * r[i, k]
        T.copy(out, output[row, 0, part * tile])
        T.pdl_trigger()

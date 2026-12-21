# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retained HC4/H5120 shifted mHC schedules for SM120."""

HIDDEN_SIZE = 5120
HC_MULT = 4
FUSED_TOKENS = 32
FUSED_CONFIG = (6, 4, 128)  # tile_n, split_k, threads
TILED_POST_TOKENS = 40
TILED_POST_TOKEN_COUNTS = (32, 40)
PRENORM_SPLITS = 64


def supports(hidden_size: int, hc_mult: int) -> bool:
    return (hidden_size, hc_mult) == (HIDDEN_SIZE, HC_MULT)


def get_tiled_post_kernel():
    # TileLang is needed only by this optional SM120 path.
    from ._sm120_mhc_post import tiled_post

    return tiled_post

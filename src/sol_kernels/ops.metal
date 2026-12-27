// SPDX-License-Identifier: MIT AND Apache-2.0
// Adapted from Apple MLX Steel Attention (MIT) via PipeNetwork/minimax-h3-mlx sol_attn.py (Apache-2.0).

struct MaxOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); } };
struct SumOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x + y; } };
struct MulOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x * y; } };
struct ExpSubOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); } };
struct DivOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x / y; } };

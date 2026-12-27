// SPDX-License-Identifier: Apache-2.0
// Video Sparse Attention (VSA) Metal SIMD-group MMA kernel adapted from PipeNetwork/minimax-h3-mlx / FastVideo.
    // VSA Metal SIMD-group MMA kernel (v2): contiguous [H, n_tiles, TILE, D].
    // BK is an MLX metal_kernel template int (32 for bf16/f16, 16 for fp32).
    constexpr int D = 128;
    constexpr int NSG = 4;
    constexpr int NT = NSG * 32;
    constexpr int NKB = BK / 8;
    constexpr int RB = 1;
    constexpr int LD = D + 8;
    constexpr float NEG = -3.0e38f;
    threadgroup T ksm[BK * LD];
    threadgroup T vsm[BK * LD];

    uint tid = thread_position_in_threadgroup.x;
    uint sid = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int qsub = (int)threadgroup_position_in_grid.x;
    int q_tile = (int)threadgroup_position_in_grid.y;
    int head = (int)threadgroup_position_in_grid.z;
    int n_tiles = meta_i[3];
    int k_max = meta_i[4];
    int n_prefix = meta_i[5];
    int n_video = meta_i[6];
    float scale_log2 = meta_f[0] * 1.44269504088896341f;
    int qt = n_prefix + q_tile;
    int q_valid = vbs[qt];
    int row_base = qsub * NSG * 8 * RB;
    if (row_base >= q_valid) {
        return;
    }
    int row_stride = D;
    int srow0 = row_base + (int)sid * 8 * RB;
    int fm = (int)(((lane / 4) & 4) + ((lane / 2) % 4));
    int fn = (int)(((lane / 4) & 2) * 2 + (lane % 2) * 2);

    long head_base = (long)head * (long)n_tiles * (long)TILE * (long)D;

    simdgroup_matrix<T, 8, 8> qf[RB][16];
    simdgroup_matrix<float, 8, 8> acc[RB][16];
    for (int r = 0; r < RB; r++) {
        device const T *qp = q + head_base + ((long)qt * TILE + srow0 + r * 8) * D;
        for (int kk = 0; kk < 16; kk++) {
            simdgroup_load(qf[r][kk], qp + kk * 8, row_stride);
            acc[r][kk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    float row_m[RB];
    float row_l[RB];
    for (int r = 0; r < RB; r++) {
        row_m[r] = NEG;
        row_l[r] = 0.0f;
    }

    int nsel = block_num[head * n_video + q_tile];
    for (int s = 0; s < nsel; s++) {
        int kt = block_idx[(head * n_video + q_tile) * k_max + s];
        int k_valid = vbs[kt];
        long tile_base = head_base + (long)kt * (long)TILE * (long)D;
        for (int j0 = 0; j0 < k_valid; j0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = (int)tid; i < BK * (D / 4); i += NT) {
                int row = i / (D / 4);
                int c4 = i - row * (D / 4);
                int src_row = j0 + row;
                if (src_row < k_valid) {
                    long src = tile_base + (long)src_row * D + c4 * 4;
                    *(threadgroup vec<T, 4> *)(ksm + row * LD + c4 * 4) = *(device const vec<T, 4> *)(k + src);
                    *(threadgroup vec<T, 4> *)(vsm + row * LD + c4 * 4) = *(device const vec<T, 4> *)(v + src);
                } else {
                    *(threadgroup vec<T, 4> *)(ksm + row * LD + c4 * 4) = vec<T, 4>(T(0));
                    *(threadgroup vec<T, 4> *)(vsm + row * LD + c4 * 4) = vec<T, 4>(T(0));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> sf[RB][NKB];
            for (int r = 0; r < RB; r++) {
                for (int c = 0; c < NKB; c++) {
                    sf[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
            for (int kk = 0; kk < 16; kk++) {
                for (int c = 0; c < NKB; c++) {
                    simdgroup_matrix<T, 8, 8> km;
                    simdgroup_load(km, (const threadgroup T *)(ksm + c * 8 * LD + kk * 8), LD, ulong2(0, 0), true);
                    for (int r = 0; r < RB; r++) {
                        simdgroup_multiply_accumulate(sf[r][c], qf[r][kk], km, sf[r][c]);
                    }
                }
            }

            simdgroup_matrix<T, 8, 8> pf[RB][NKB];
            for (int r = 0; r < RB; r++) {
                float cmax = NEG;
                for (int c = 0; c < NKB; c++) {
                    for (int e = 0; e < 2; e++) {
                        int col = j0 + c * 8 + fn + e;
                        float sc = (col < k_valid) ? sf[r][c].thread_elements()[e] * scale_log2 : NEG;
                        sf[r][c].thread_elements()[e] = sc;
                        cmax = metal::max(cmax, sc);
                    }
                }
                cmax = metal::max(cmax, simd_shuffle_xor(cmax, ushort(1)));
                cmax = metal::max(cmax, simd_shuffle_xor(cmax, ushort(8)));
                float m_new = metal::max(row_m[r], cmax);
                float alpha = metal::fast::exp2(row_m[r] - m_new);
                row_m[r] = m_new;
                row_l[r] *= alpha;
                for (int c = 0; c < NKB; c++) {
                    for (int e = 0; e < 2; e++) {
                        float p = metal::fast::exp2(sf[r][c].thread_elements()[e] - m_new);
                        row_l[r] += p;
                        pf[r][c].thread_elements()[e] = static_cast<T>(p);
                    }
                }
                for (int kk = 0; kk < 16; kk++) {
                    acc[r][kk].thread_elements()[0] *= alpha;
                    acc[r][kk].thread_elements()[1] *= alpha;
                }
            }
            for (int kk = 0; kk < 16; kk++) {
                for (int c = 0; c < NKB; c++) {
                    simdgroup_matrix<T, 8, 8> vm;
                    simdgroup_load(vm, (const threadgroup T *)(vsm + c * 8 * LD + kk * 8), LD);
                    for (int r = 0; r < RB; r++) {
                        simdgroup_multiply_accumulate(acc[r][kk], pf[r][c], vm, acc[r][kk]);
                    }
                }
            }
        }
    }

    for (int r = 0; r < RB; r++) {
        float l = row_l[r];
        l += simd_shuffle_xor(l, ushort(1));
        l += simd_shuffle_xor(l, ushort(8));
        float inv = l > 0.0f ? 1.0f / l : 0.0f;
        int orow = srow0 + r * 8 + fm;
        if (orow < q_valid) {
            device T *op = out + head_base + ((long)qt * TILE + orow) * D + fn;
            for (int kk = 0; kk < 16; kk++) {
                op[kk * 8] = static_cast<T>(acc[r][kk].thread_elements()[0] * inv);
                op[kk * 8 + 1] = static_cast<T>(acc[r][kk].thread_elements()[1] * inv);
            }
        }
    }

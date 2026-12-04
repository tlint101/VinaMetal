// ============================================================================
// Kernel 2: Single-Point Scoring, BFGS / RILC-BFGS / L-BFGS & Chunked MC Search
// Coalesced SoA workspace layout tuned for Apple Silicon 32-wide SIMD groups.
// ============================================================================

constant int LBFGS_M = 6;
constant int BFGS_MAX_DOF = 22;  // Packed upper-triangular BFGS for N_tor <= 16; L-BFGS above
constant float PI_F = 3.14159265358979323846f;

constant float HUNT_V_INTER = 10.0f;
constant float HUNT_V_INTRA = 1.5f;
constant float AUTHENTIC_V = 1000.0f;

inline uint tri_idx(int i, int j, int n) {
    int a = min(i, j);
    int b = max(i, j);
    return uint(a * n - ((a * (a - 1)) >> 1) + (b - a));
}

inline void apply_pose_step_soa(
    device const float* in_pose,
    device const float* step,
    float alpha,
    int num_torsions,
    uint S,
    uint tid,
    device float* out_pose
) {
    out_pose[0u * S + tid] = fma(alpha, step[0u * S + tid], in_pose[0u * S + tid]);
    out_pose[1u * S + tid] = fma(alpha, step[1u * S + tid], in_pose[1u * S + tid]);
    out_pose[2u * S + tid] = fma(alpha, step[2u * S + tid], in_pose[2u * S + tid]);

    float4 q = float4(
        in_pose[3u * S + tid],
        in_pose[4u * S + tid],
        in_pose[5u * S + tid],
        in_pose[6u * S + tid]
    );
    float3 rot = alpha * float3(
        step[3u * S + tid],
        step[4u * S + tid],
        step[5u * S + tid]
    );
    float4 q_new = quat_increment(q, rot);
    out_pose[3u * S + tid] = q_new.x;
    out_pose[4u * S + tid] = q_new.y;
    out_pose[5u * S + tid] = q_new.z;
    out_pose[6u * S + tid] = q_new.w;

    for (int t = 0; t < num_torsions; ++t) {
        out_pose[uint(7 + t) * S + tid] = fma(
            alpha, step[uint(6 + t) * S + tid], in_pose[uint(7 + t) * S + tid]
        );
    }
}

inline float vec_dot_soa(device const float* a, device const float* b, int n, uint S, uint tid) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        uint off = uint(i) * S + tid;
        acc = fma(a[off], b[off], acc);
    }
    return acc;
}

inline void copy_soa(device const float* src, device float* dst, int n, uint S, uint tid) {
    for (int i = 0; i < n; ++i) {
        uint off = uint(i) * S + tid;
        dst[off] = src[off];
    }
}

inline void load_aos_to_soa(device const float* aos, device float* soa, int n, uint S, uint tid) {
    for (int i = 0; i < n; ++i) {
        soa[uint(i) * S + tid] = aos[i];
    }
}

inline void store_soa_to_aos(device const float* soa, device float* aos, int n, uint S, uint tid) {
    for (int i = 0; i < n; ++i) {
        aos[i] = soa[uint(i) * S + tid];
    }
}

// ============================================================================
// Single-Point Pose Scoring & Analytical Gradient Kernel (grid or non_cache)
// ============================================================================

kernel void score_poses(
    constant GridParams& gp [[buffer(0)]],
    constant CellListParams& cp [[buffer(1)]],
    constant PrecalcParams& pp [[buffer(2)]],
    constant ScorePosesParams& sp [[buffer(3)]],
    device const float* grids [[buffer(4)]],
    device const ReceptorAtom* receptor_atoms [[buffer(5)]],
    device const int* cell_offsets [[buffer(6)]],
    device const int* cell_atom_indices [[buffer(7)]],
    device const float2* precalc_smooth [[buffer(8)]],
    device const LigandDescriptor* descs [[buffer(9)]],
    device const int* pose_ligand_ids [[buffer(10)]],
    device const LigandAtom* atoms [[buffer(11)]],
    device const TorsionNode* nodes [[buffer(12)]],
    device const IntraPair* intra_pairs [[buffer(13)]],
    device const float* poses [[buffer(14)]],
    device float2* out_energies [[buffer(15)]],
    device float* out_grads [[buffer(16)]],
    device float* out_coords [[buffer(17)]],
    device float3* scratch_v3 [[buffer(18)]],
    device float4* scratch_q4 [[buffer(19)]],
    device float* scratch_pg [[buffer(20)]],
    constant ChargeScoringParams& csp [[buffer(21)]],
    device const float* rec_charges [[buffer(22)]],
    device const float* atom_volumes [[buffer(23)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= sp.num_poses) {
        return;
    }

    uint S = sp.num_poses;
    LigandDescriptor desc = descs[pose_ligand_ids[tid]];
    int pose_len = 7 + desc.num_torsions;
    int dof = 6 + desc.num_torsions;

    // Coalesced SoA slices
    device float3* w_coords = scratch_v3;
    device float3* a_grads = w_coords + sp.max_atoms * S;
    device float3* n_orig = a_grads + sp.max_atoms * S;
    device float3* n_axis = n_orig + sp.max_nodes * S;
    device float3* n_force = n_axis + sp.max_nodes * S;
    device float3* n_torque = n_force + sp.max_nodes * S;
    device float4* n_quats = scratch_q4;

    device float* pose_soa = scratch_pg;
    device float* grad_soa = pose_soa + sp.pose_stride * S;

    load_aos_to_soa(poses + tid * sp.pose_stride, pose_soa, pose_len, S, tid);

    float e_inter = 0.0f;
    float e_intra = 0.0f;
    bool use_nc = (sp.use_non_cache != 0u);
    eval_energy_and_grad_soa(
        grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
        cell_offsets, cell_atom_indices,
        precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
        pose_soa, S, tid, sp.v_curl, sp.v_curl, use_nc,
        w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
        grad_soa, e_inter, e_intra
    );

    out_energies[tid] = float2(e_inter, e_intra);
    store_soa_to_aos(grad_soa, out_grads + tid * sp.grad_stride, dof, S, tid);

    device float* dst_c = out_coords + tid * sp.max_atoms * 3u;
    for (int a = 0; a < desc.num_atoms; ++a) {
        float3 c = w_coords[uint(a) * S + tid];
        dst_c[a * 3 + 0] = c.x;
        dst_c[a * 3 + 1] = c.y;
        dst_c[a * 3 + 2] = c.z;
    }
}

// ============================================================================
// Local Optimization: Coalesced SoA BFGS / RILC-BFGS & L-BFGS (m=6)
// ============================================================================

inline float local_minimize_soa(
    device const float* grids,
    constant GridParams& gp,
    constant CellListParams& cp,
    constant ChargeScoringParams& csp,
    device const ReceptorAtom* receptor_atoms,
    device const float* rec_charges,
    device const float* atom_volumes,
    device const int* cell_offsets,
    device const int* cell_atom_indices,
    device const float2* precalc_smooth,
    constant PrecalcParams& pp,
    device const LigandAtom* atoms,
    device const TorsionNode* nodes,
    device const IntraPair* intra_pairs,
    LigandDescriptor desc,
    uint max_iters,
    uint optimizer_mode,
    float v_inter_curl,
    float v_intra_curl,
    bool use_non_cache,
    uint S,
    uint tid,
    device float* pose_soa,
    device float3* w_coords,
    device float3* a_grads,
    device float3* n_orig,
    device float4* n_quats,
    device float3* n_axis,
    device float3* n_force,
    device float3* n_torque,
    device float* opt_ws,           // SoA workspace starting at pose_orig
    uint max_pose_len,
    uint max_dof,
    thread float& out_e_inter,
    thread float& out_e_intra
) {
    int n_tor = desc.num_torsions;
    int dof = 6 + n_tor;
    int pose_len = 7 + n_tor;

    device float* pose_orig = opt_ws;
    device float* pose_trial = pose_orig + max_pose_len * S;
    device float* g = pose_trial + max_pose_len * S;
    device float* g_trial = g + max_dof * S;
    device float* p = g_trial + max_dof * S;
    device float* s_vec = p + max_dof * S;
    device float* y_vec = s_vec + max_dof * S;
    device float* hy_vec = y_vec + max_dof * S;
    device float* mat_area = hy_vec + max_dof * S;

    bool use_lbfgs = (optimizer_mode == OPT_LBFGS) || (dof > BFGS_MAX_DOF);
    int ls_trials = (optimizer_mode == OPT_RILC_BFGS) ? 7 : 10;
    uint iter_limit = (optimizer_mode == OPT_RILC_BFGS) ? max(10u, (max_iters * 2u) / 3u) : max_iters;

    float e_inter = 0.0f;
    float e_intra = 0.0f;
    float f0 = eval_energy_and_grad_soa(
        grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
        cell_offsets, cell_atom_indices,
        precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
        pose_soa, S, tid, v_inter_curl, v_intra_curl, use_non_cache,
        w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
        g, e_inter, e_intra
    );

    if (!isfinite(f0)) {
        out_e_inter = e_inter;
        out_e_intra = e_intra;
        return f0;
    }

    float f_orig = f0;
    float e_inter_orig = e_inter;
    float e_intra_orig = e_intra;
    copy_soa(pose_soa, pose_orig, pose_len, S, tid);

    uint h_size = uint((dof * (dof + 1)) >> 1);
    if (!use_lbfgs) {
        for (uint k = 0u; k < h_size; ++k) mat_area[k * S + tid] = 0.0f;
        for (int i = 0; i < dof; ++i) mat_area[tri_idx(i, i, dof) * S + tid] = 1.0f;
    }

    device float* lbfgs_S = mat_area;
    device float* lbfgs_Y = lbfgs_S + (uint(LBFGS_M) * max_dof) * S;
    device float* lbfgs_rho = lbfgs_Y + (uint(LBFGS_M) * max_dof) * S;
    device float* lbfgs_a = lbfgs_rho + uint(LBFGS_M) * S;
    int hist_count = 0;
    int hist_head = 0;
    float lbfgs_gamma = 1.0f;

    for (uint iter = 0; iter < iter_limit; ++iter) {
        float g_norm2 = vec_dot_soa(g, g, dof, S, tid);
        if (!(sqrt(g_norm2) >= 1e-5f)) {
            break;
        }

        if (!use_lbfgs) {
            for (int i = 0; i < dof; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < dof; ++j) {
                    acc = fma(mat_area[tri_idx(i, j, dof) * S + tid], g[uint(j) * S + tid], acc);
                }
                p[uint(i) * S + tid] = -acc;
            }
        } else {
            copy_soa(g, p, dof, S, tid);
            for (int k = 0; k < hist_count; ++k) {
                uint slot = uint((hist_head - 1 - k + LBFGS_M) % LBFGS_M);
                device float* sk = lbfgs_S + (slot * max_dof) * S;
                device float* yk = lbfgs_Y + (slot * max_dof) * S;
                float a_k = lbfgs_rho[slot * S + tid] * vec_dot_soa(sk, p, dof, S, tid);
                lbfgs_a[slot * S + tid] = a_k;
                for (int i = 0; i < dof; ++i) {
                    uint off = uint(i) * S + tid;
                    p[off] = fma(-a_k, yk[off], p[off]);
                }
            }
            for (int i = 0; i < dof; ++i) {
                p[uint(i) * S + tid] *= lbfgs_gamma;
            }
            for (int k = hist_count - 1; k >= 0; --k) {
                uint slot = uint((hist_head - 1 - k + LBFGS_M) % LBFGS_M);
                device float* sk = lbfgs_S + (slot * max_dof) * S;
                device float* yk = lbfgs_Y + (slot * max_dof) * S;
                float beta = lbfgs_rho[slot * S + tid] * vec_dot_soa(yk, p, dof, S, tid);
                float coeff = lbfgs_a[slot * S + tid] - beta;
                for (int i = 0; i < dof; ++i) {
                    uint off = uint(i) * S + tid;
                    p[off] = fma(coeff, sk[off], p[off]);
                }
            }
            for (int i = 0; i < dof; ++i) {
                uint off = uint(i) * S + tid;
                p[off] = -p[off];
            }
        }

        float pg = vec_dot_soa(p, g, dof, S, tid);
        bool reset_to_sd = false;
        if (pg >= 0.0f || !isfinite(pg)) {
            for (int i = 0; i < dof; ++i) {
                uint off = uint(i) * S + tid;
                p[off] = -g[off];
            }
            pg = -g_norm2;
            reset_to_sd = true;
            if (!use_lbfgs) {
                for (uint k = 0u; k < h_size; ++k) mat_area[k * S + tid] = 0.0f;
                for (int i = 0; i < dof; ++i) mat_area[tri_idx(i, i, dof) * S + tid] = 1.0f;
            } else {
                hist_count = 0;
                hist_head = 0;
                lbfgs_gamma = 1.0f;
            }
        }

        float alpha = 1.0f;
        float alpha_used = 1.0f;
        float f1 = f0;
        float e1_inter = e_inter;
        float e1_intra = e_intra;
        bool armijo_ok = false;

        for (int trial = 0; trial < ls_trials; ++trial) {
            alpha_used = alpha;
            apply_pose_step_soa(pose_soa, p, alpha_used, n_tor, S, tid, pose_trial);
            f1 = eval_energy_and_grad_soa(
                grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
                cell_offsets, cell_atom_indices,
                precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
                pose_trial, S, tid, v_inter_curl, v_intra_curl, use_non_cache,
                w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
                g_trial, e1_inter, e1_intra
            );
            if (isfinite(f1) && (f1 - f0 < 0.0001f * alpha_used * pg)) {
                armijo_ok = true;
                break;
            }
            alpha *= 0.5f;
        }

        if (!isfinite(f1)) {
            break;
        }

        if (!armijo_ok && !(f1 < f0)) {
            if (reset_to_sd || iter == 0u) {
                break;
            }
            if (!use_lbfgs) {
                for (uint k = 0u; k < h_size; ++k) mat_area[k * S + tid] = 0.0f;
                for (int i = 0; i < dof; ++i) mat_area[tri_idx(i, i, dof) * S + tid] = 1.0f;
            } else {
                hist_count = 0;
                hist_head = 0;
                lbfgs_gamma = 1.0f;
            }
            continue;
        }

        for (int i = 0; i < dof; ++i) {
            uint off = uint(i) * S + tid;
            s_vec[off] = alpha_used * p[off];
            y_vec[off] = g_trial[off] - g[off];
        }
        float ys = vec_dot_soa(y_vec, s_vec, dof, S, tid);
        float yy = vec_dot_soa(y_vec, y_vec, dof, S, tid);

        copy_soa(pose_trial, pose_soa, pose_len, S, tid);
        copy_soa(g_trial, g, dof, S, tid);
        f0 = f1;
        e_inter = e1_inter;
        e_intra = e1_intra;

        if (iter == 0u && !use_lbfgs && yy > 1e-12f && ys > 1e-12f) {
            float scale0 = ys / yy;
            for (int i = 0; i < dof; ++i) {
                mat_area[tri_idx(i, i, dof) * S + tid] = scale0;
            }
        }

        if (ys > 1e-7f && isfinite(ys)) {
            if (!use_lbfgs) {
                for (int i = 0; i < dof; ++i) {
                    float acc = 0.0f;
                    for (int j = 0; j < dof; ++j) {
                        acc = fma(mat_area[tri_idx(i, j, dof) * S + tid], y_vec[uint(j) * S + tid], acc);
                    }
                    hy_vec[uint(i) * S + tid] = acc;
                }
                float yhy = vec_dot_soa(y_vec, hy_vec, dof, S, tid);
                float inv_ys = 1.0f / ys;
                float coef = (1.0f + yhy * inv_ys) * inv_ys;

                for (int i = 0; i < dof; ++i) {
                    uint ioff = uint(i) * S + tid;
                    float si = s_vec[ioff];
                    float hyi = hy_vec[ioff];
                    for (int j = i; j < dof; ++j) {
                        uint joff = uint(j) * S + tid;
                        uint h_off = tri_idx(i, j, dof) * S + tid;
                        mat_area[h_off] += coef * si * s_vec[joff] - inv_ys * (hyi * s_vec[joff] + si * hy_vec[joff]);
                    }
                }
            } else if (yy > 1e-12f) {
                uint slot = uint(hist_head);
                device float* sk = lbfgs_S + (slot * max_dof) * S;
                device float* yk = lbfgs_Y + (slot * max_dof) * S;
                copy_soa(s_vec, sk, dof, S, tid);
                copy_soa(y_vec, yk, dof, S, tid);
                lbfgs_rho[slot * S + tid] = 1.0f / ys;
                lbfgs_gamma = ys / yy;
                hist_head = (hist_head + 1) % LBFGS_M;
                if (hist_count < LBFGS_M) hist_count += 1;
            }
        }
    }

    if (!(f0 <= f_orig)) {
        copy_soa(pose_orig, pose_soa, pose_len, S, tid);
        f0 = f_orig;
        e_inter = e_inter_orig;
        e_intra = e_intra_orig;
    }

    out_e_inter = e_inter;
    out_e_intra = e_intra;
    return f0;
}

// ============================================================================
// Chunked Parallel Monte Carlo + Local Minimization Kernel (Single & Batch)
// ============================================================================

kernel void dock_mc_chunk(
    constant GridParams& gp [[buffer(0)]],
    constant CellListParams& cp [[buffer(1)]],
    constant PrecalcParams& pp [[buffer(2)]],
    constant SearchParams& sp [[buffer(3)]],
    device const float* grids [[buffer(4)]],
    device const ReceptorAtom* receptor_atoms [[buffer(5)]],
    device const int* cell_offsets [[buffer(6)]],
    device const int* cell_atom_indices [[buffer(7)]],
    device const float2* precalc_smooth [[buffer(8)]],
    device const LigandDescriptor* descs [[buffer(9)]],
    device const int* chain_ligand_ids [[buffer(10)]],
    device const LigandAtom* atoms [[buffer(11)]],
    device const TorsionNode* nodes [[buffer(12)]],
    device const IntraPair* intra_pairs [[buffer(13)]],
    device float* cur_poses [[buffer(14)]],
    device float2* cur_energies [[buffer(15)]],
    device float* best_poses [[buffer(16)]],
    device float2* best_energies [[buffer(17)]],
    device PcgRng* chain_rngs [[buffer(18)]],
    device float3* scratch_v3 [[buffer(19)]],
    device float4* scratch_q4 [[buffer(20)]],
    device float* scratch_bfgs [[buffer(21)]],
    constant ChargeScoringParams& csp [[buffer(22)]],
    device const float* rec_charges [[buffer(23)]],
    device const float* atom_volumes [[buffer(24)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= sp.total_chains) {
        return;
    }

    uint S = sp.total_chains;
    int lig_id = chain_ligand_ids[tid];
    LigandDescriptor desc = descs[lig_id];
    int n_tor = desc.num_torsions;
    int pose_len = 7 + n_tor;
    uint max_dof = 6u + sp.max_torsions;

    device float* cur_pose_aos = cur_poses + tid * sp.pose_stride;
    device float* best_pose_aos = best_poses + tid * sp.pose_stride;

    // 100% unit-stride SoA slices across all S chains
    device float3* w_coords = scratch_v3;
    device float3* a_grads = w_coords + sp.max_atoms * S;
    device float3* n_orig = a_grads + sp.max_atoms * S;
    device float3* n_axis = n_orig + sp.max_nodes * S;
    device float3* n_force = n_axis + sp.max_nodes * S;
    device float3* n_torque = n_force + sp.max_nodes * S;
    device float4* n_quats = scratch_q4;

    device float* cur_pose_soa = scratch_bfgs;
    device float* cand_pose_soa = cur_pose_soa + sp.pose_stride * S;
    device float* opt_ws = cand_pose_soa + sp.pose_stride * S;

    bool init_random = (sp.flags & 1u) != 0u;
    bool local_only = (sp.flags & 2u) != 0u;
    bool use_non_cache = (sp.flags & 4u) != 0u;

    PcgRng rng;
    float2 cur_e;
    float2 best_e;

    if (sp.chunk_index == 0u) {
        rng = pcg_init(sp.seed, tid);
        if (init_random) {
            cur_pose_soa[0u * S + tid] = rng_uniform(rng, sp.box_min_x, sp.box_max_x);
            cur_pose_soa[1u * S + tid] = rng_uniform(rng, sp.box_min_y, sp.box_max_y);
            cur_pose_soa[2u * S + tid] = rng_uniform(rng, sp.box_min_z, sp.box_max_z);
            float4 q0 = rng_unit_quat(rng);
            cur_pose_soa[3u * S + tid] = q0.x;
            cur_pose_soa[4u * S + tid] = q0.y;
            cur_pose_soa[5u * S + tid] = q0.z;
            cur_pose_soa[6u * S + tid] = q0.w;
            for (int t = 0; t < n_tor; ++t) {
                cur_pose_soa[uint(7 + t) * S + tid] = rng_uniform(rng, -PI_F, PI_F);
            }
        } else {
            load_aos_to_soa(cur_pose_aos, cur_pose_soa, pose_len, S, tid);
        }

        if (local_only) {
            float e_inter = 0.0f;
            float e_intra = 0.0f;
            local_minimize_soa(
                grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
                cell_offsets, cell_atom_indices,
                precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
                sp.max_bfgs_iters, sp.optimizer_mode, AUTHENTIC_V, AUTHENTIC_V, use_non_cache,
                S, tid, cur_pose_soa,
                w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
                opt_ws, sp.pose_stride, max_dof,
                e_inter, e_intra
            );
            cur_e = float2(e_inter, e_intra);
            cur_energies[tid] = cur_e;
            best_energies[tid] = cur_e;
            store_soa_to_aos(cur_pose_soa, cur_pose_aos, pose_len, S, tid);
            store_soa_to_aos(cur_pose_soa, best_pose_aos, pose_len, S, tid);
            chain_rngs[tid] = rng;
            return;
        }

        float h_inter = 0.0f;
        float h_intra = 0.0f;
        local_minimize_soa(
            grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
            cell_offsets, cell_atom_indices,
            precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
            sp.max_bfgs_iters, sp.optimizer_mode, HUNT_V_INTER, HUNT_V_INTRA, use_non_cache,
            S, tid, cur_pose_soa,
            w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
            opt_ws, sp.pose_stride, max_dof,
            h_inter, h_intra
        );
        cur_e = float2(h_inter, h_intra);

        copy_soa(cur_pose_soa, cand_pose_soa, pose_len, S, tid);
        float b_inter = 0.0f;
        float b_intra = 0.0f;
        local_minimize_soa(
            grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
            cell_offsets, cell_atom_indices,
            precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
            sp.max_bfgs_iters, sp.optimizer_mode, AUTHENTIC_V, AUTHENTIC_V, use_non_cache,
            S, tid, cand_pose_soa,
            w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
            opt_ws, sp.pose_stride, max_dof,
            b_inter, b_intra
        );
        best_e = float2(b_inter, b_intra);
        store_soa_to_aos(cand_pose_soa, best_pose_aos, pose_len, S, tid);
    } else {
        rng = chain_rngs[tid];
        cur_e = cur_energies[tid];
        best_e = best_energies[tid];
        load_aos_to_soa(cur_pose_aos, cur_pose_soa, pose_len, S, tid);
    }

    float cur_total = cur_e.x + cur_e.y;
    float best_total = best_e.x + best_e.y;
    float gyration = max(1.0f, desc.gyration_radius);
    uint num_mut_choices = uint(2 + n_tor);

    for (uint step = 0u; step < sp.steps_per_chunk; ++step) {
        copy_soa(cur_pose_soa, cand_pose_soa, pose_len, S, tid);

        uint which = pcg_next(rng) % num_mut_choices;
        if (which == 0u) {
            float3 dp = sp.mutation_amplitude * rng_in_sphere(rng);
            cand_pose_soa[0u * S + tid] = clamp(cand_pose_soa[0u * S + tid] + dp.x, sp.box_min_x, sp.box_max_x);
            cand_pose_soa[1u * S + tid] = clamp(cand_pose_soa[1u * S + tid] + dp.y, sp.box_min_y, sp.box_max_y);
            cand_pose_soa[2u * S + tid] = clamp(cand_pose_soa[2u * S + tid] + dp.z, sp.box_min_z, sp.box_max_z);
        } else if (which == 1u) {
            float3 rot_vec = (sp.mutation_amplitude / gyration) * rng_in_sphere(rng);
            float4 q = float4(
                cand_pose_soa[3u * S + tid],
                cand_pose_soa[4u * S + tid],
                cand_pose_soa[5u * S + tid],
                cand_pose_soa[6u * S + tid]
            );
            float4 q_mut = quat_increment(q, rot_vec);
            cand_pose_soa[3u * S + tid] = q_mut.x;
            cand_pose_soa[4u * S + tid] = q_mut.y;
            cand_pose_soa[5u * S + tid] = q_mut.z;
            cand_pose_soa[6u * S + tid] = q_mut.w;
        } else {
            int tor_idx = int(which - 2u);
            cand_pose_soa[uint(7 + tor_idx) * S + tid] = rng_uniform(rng, -PI_F, PI_F);
        }

        float cand_inter = 0.0f;
        float cand_intra = 0.0f;
        float cand_total = local_minimize_soa(
            grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
            cell_offsets, cell_atom_indices,
            precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
            sp.max_bfgs_iters, sp.optimizer_mode, HUNT_V_INTER, HUNT_V_INTRA, use_non_cache,
            S, tid, cand_pose_soa,
            w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
            opt_ws, sp.pose_stride, max_dof,
            cand_inter, cand_intra
        );

        if (isfinite(cand_total)) {
            float delta = cand_total - cur_total;
            bool accept = (delta < 0.0f) || (rng_uniform01(rng) < exp(-delta / sp.temperature));
            if (accept) {
                copy_soa(cand_pose_soa, cur_pose_soa, pose_len, S, tid);
                cur_e = float2(cand_inter, cand_intra);
                cur_total = cand_total;

                if (cand_total < best_total) {
                    float a_inter = 0.0f;
                    float a_intra = 0.0f;
                    float a_total = local_minimize_soa(
                        grids, gp, cp, csp, receptor_atoms, rec_charges, atom_volumes,
                        cell_offsets, cell_atom_indices,
                        precalc_smooth, pp, atoms, nodes, intra_pairs, desc,
                        sp.max_bfgs_iters, sp.optimizer_mode, AUTHENTIC_V, AUTHENTIC_V, use_non_cache,
                        S, tid, cand_pose_soa,
                        w_coords, a_grads, n_orig, n_quats, n_axis, n_force, n_torque,
                        opt_ws, sp.pose_stride, max_dof,
                        a_inter, a_intra
                    );
                    if (isfinite(a_total) && a_total < best_total) {
                        store_soa_to_aos(cand_pose_soa, best_pose_aos, pose_len, S, tid);
                        best_e = float2(a_inter, a_intra);
                        best_total = a_total;
                    }
                }
            }
        }
    }

    store_soa_to_aos(cur_pose_soa, cur_pose_aos, pose_len, S, tid);
    cur_energies[tid] = cur_e;
    best_energies[tid] = best_e;
    chain_rngs[tid] = rng;
}

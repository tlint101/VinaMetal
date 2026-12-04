// ============================================================================
// Flattened Torsion-Tree Forward & Reverse Kinematics (exact Vina match)
// Coalesced Structure-of-Arrays (SoA) memory layout: element k of thread tid
// lives at ptr[k * S + tid] so all 32 lanes of each Apple Silicon SIMD group
// issue unit-stride coalesced cache-line loads/stores.
// ============================================================================

inline void forward_kinematics_soa(
    device const LigandAtom* atoms,
    device const TorsionNode* nodes,
    LigandDescriptor desc,
    device const float* pose_soa,   // [i * S + tid]
    uint S,
    uint tid,
    device float3* world_coords,    // [a * S + tid]
    device float3* node_origins,    // [n * S + tid]
    device float4* node_quats,      // [n * S + tid]
    device float3* node_axes        // [n * S + tid]
) {
    float3 root_pos = float3(
        pose_soa[0u * S + tid],
        pose_soa[1u * S + tid],
        pose_soa[2u * S + tid]
    );
    float4 root_q = normalize(float4(
        pose_soa[3u * S + tid],
        pose_soa[4u * S + tid],
        pose_soa[5u * S + tid],
        pose_soa[6u * S + tid]
    ));

    for (int n = 0; n < desc.num_nodes; ++n) {
        TorsionNode nd = nodes[desc.node_offset + n];
        float3 w_orig;
        float4 w_quat;
        float3 w_axis;

        if (n == 0) {
            w_orig = root_pos;
            w_quat = root_q;
            w_axis = float3(0.0f, 0.0f, 1.0f);
        } else {
            uint p = uint(nd.parent_idx);
            float3 p_orig = node_origins[p * S + tid];
            float4 p_quat = node_quats[p * S + tid];
            float3 rel_orig = float3(nd.axis_origin_x, nd.axis_origin_y, nd.axis_origin_z);
            float3 local_axis = float3(nd.axis_dir_x, nd.axis_dir_y, nd.axis_dir_z);

            w_orig = p_orig + quat_rotate(p_quat, rel_orig);
            w_axis = quat_rotate(p_quat, local_axis);
            float theta = pose_soa[uint(7 + nd.torsion_idx) * S + tid];
            float4 local_rot = quat_from_angle_axis(local_axis, theta);
            w_quat = normalize(quat_mul(p_quat, local_rot));
        }

        uint un = uint(n);
        node_origins[un * S + tid] = w_orig;
        node_quats[un * S + tid] = w_quat;
        node_axes[un * S + tid] = w_axis;

        for (int a = nd.atom_begin; a < nd.atom_end; ++a) {
            LigandAtom la = atoms[desc.atom_offset + a];
            float3 r_local = float3(la.rel_x, la.rel_y, la.rel_z);
            world_coords[uint(a) * S + tid] = w_orig + quat_rotate(w_quat, r_local);
        }
    }
}

inline void backward_kinematics_soa(
    device const TorsionNode* nodes,
    LigandDescriptor desc,
    uint S,
    uint tid,
    device const float3* world_coords,
    device const float3* atom_grads,
    device const float3* node_origins,
    device const float3* node_axes,
    device float3* node_force,
    device float3* node_torque,
    device float* out_grad_soa      // [d * S + tid]
) {
    for (int n = 0; n < desc.num_nodes; ++n) {
        TorsionNode nd = nodes[desc.node_offset + n];
        uint un = uint(n);
        float3 orig = node_origins[un * S + tid];
        float3 f_sum = float3(0.0f);
        float3 t_sum = float3(0.0f);
        for (int a = nd.atom_begin; a < nd.atom_end; ++a) {
            uint ua = uint(a);
            float3 g = atom_grads[ua * S + tid];
            f_sum += g;
            t_sum += cross(world_coords[ua * S + tid] - orig, g);
        }
        node_force[un * S + tid] = f_sum;
        node_torque[un * S + tid] = t_sum;
    }

    for (int n = desc.num_nodes - 1; n >= 1; --n) {
        TorsionNode nd = nodes[desc.node_offset + n];
        uint un = uint(n);
        uint up = uint(nd.parent_idx);
        float3 f_n = node_force[un * S + tid];
        float3 t_n = node_torque[un * S + tid];

        out_grad_soa[uint(6 + nd.torsion_idx) * S + tid] = dot(t_n, node_axes[un * S + tid]);

        node_force[up * S + tid] += f_n;
        node_torque[up * S + tid] += t_n + cross(node_origins[un * S + tid] - node_origins[up * S + tid], f_n);
    }

    float3 root_f = node_force[tid];
    float3 root_t = node_torque[tid];
    out_grad_soa[0u * S + tid] = root_f.x;
    out_grad_soa[1u * S + tid] = root_f.y;
    out_grad_soa[2u * S + tid] = root_f.z;
    out_grad_soa[3u * S + tid] = root_t.x;
    out_grad_soa[4u * S + tid] = root_t.y;
    out_grad_soa[5u * S + tid] = root_t.z;
}

inline float eval_energy_and_grad_soa(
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
    device const float* pose_soa,
    uint S,
    uint tid,
    float v_inter_curl,
    float v_intra_curl,
    bool use_non_cache,
    device float3* world_coords,
    device float3* atom_grads,
    device float3* node_origins,
    device float4* node_quats,
    device float3* node_axes,
    device float3* node_force,
    device float3* node_torque,
    device float* out_grad_soa,
    thread float& out_e_inter,
    thread float& out_e_intra
) {
    forward_kinematics_soa(
        atoms, nodes, desc, pose_soa, S, tid,
        world_coords, node_origins, node_quats, node_axes
    );

    float e_inter = 0.0f;
    for (int a = 0; a < desc.num_atoms; ++a) {
        uint ua = uint(a);
        LigandAtom la = atoms[desc.atom_offset + a];
        if (la.xs_type >= 0) {
            float3 g_atom;
            float3 wc = world_coords[ua * S + tid];
            if (use_non_cache) {
                e_inter += non_cache_eval_and_grad(
                    gp, cp, pp, csp, receptor_atoms, rec_charges, atom_volumes,
                    cell_offsets, cell_atom_indices, precalc_smooth,
                    la.xs_type, la.charge, wc, v_inter_curl, g_atom
                );
            } else if (la.grid_type_idx >= 0) {
                e_inter += trilinear_eval_and_grad(
                    grids, gp, la.grid_type_idx, la.charge, wc, v_inter_curl, g_atom
                );
            } else {
                g_atom = float3(0.0f);
            }
            atom_grads[ua * S + tid] = g_atom;
        } else {
            atom_grads[ua * S + tid] = float3(0.0f);
        }
    }

    float intra_max_cutoff_sq = pp.cutoff_sq;
    if (FC_HAS_SOLV_Q && ((csp.intra_has_charge & 1u) != 0u)) {
        intra_max_cutoff_sq = max(intra_max_cutoff_sq, csp.solv_cutoff_sq);
    }
    if (FC_HAS_ELEC && ((csp.intra_has_charge & 2u) != 0u)) {
        intra_max_cutoff_sq = max(intra_max_cutoff_sq, csp.elec_cutoff_sq);
    }

    float e_intra = 0.0f;
    for (int k = 0; k < desc.num_intra; ++k) {
        IntraPair ip = intra_pairs[desc.intra_offset + k];
        uint ui = uint(ip.atom_i);
        uint uj = uint(ip.atom_j);
        float3 r_vec = world_coords[ui * S + tid] - world_coords[uj * S + tid];
        float r2 = dot(r_vec, r_vec);
        if (r2 < intra_max_cutoff_sq) {
            float e_pair = 0.0f;
            float3 g_pair = float3(0.0f);
            if (r2 < pp.cutoff_sq) {
                float2 ed = precalc_eval_deriv(precalc_smooth, pp, ip.pair_type_idx, r2);
                e_pair = ed.x;
                g_pair = ed.y * r_vec;
            }
            if ((FC_HAS_SOLV_Q && ((csp.intra_has_charge & 1u) != 0u)) ||
                (FC_HAS_ELEC && ((csp.intra_has_charge & 2u) != 0u))) {
                LigandAtom li = atoms[desc.atom_offset + ip.atom_i];
                LigandAtom lj = atoms[desc.atom_offset + ip.atom_j];
                if (FC_HAS_SOLV_Q && ((csp.intra_has_charge & 1u) != 0u)) {
                    solv_q_pair_eval_deriv(
                        li.charge, atom_volumes[li.xs_type],
                        lj.charge, atom_volumes[lj.xs_type],
                        r2, r_vec, csp, e_pair, g_pair
                    );
                }
                if (FC_HAS_ELEC && ((csp.intra_has_charge & 2u) != 0u)) {
                    elec_pair_eval_deriv(
                        li.charge, lj.charge,
                        r2, r_vec, csp, e_pair, g_pair
                    );
                }
            }
            curl_energy_deriv(e_pair, g_pair, v_intra_curl);
            e_intra += e_pair;
            atom_grads[ui * S + tid] += g_pair;
            atom_grads[uj * S + tid] -= g_pair;
        }
    }

    backward_kinematics_soa(
        nodes, desc, S, tid,
        world_coords, atom_grads, node_origins, node_axes,
        node_force, node_torque, out_grad_soa
    );

    out_e_inter = e_inter;
    out_e_intra = e_intra;
    return e_inter + e_intra;
}

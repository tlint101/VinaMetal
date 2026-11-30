// ============================================================================
// Kernel 1: Parallel 3D Affinity Grid Precomputation & Trilinear Evaluation
// ============================================================================

kernel void compute_affinity_grids(
    constant GridParams& gp [[buffer(0)]],
    constant CellListParams& cp [[buffer(1)]],
    constant PrecalcParams& pp [[buffer(2)]],
    device const int* active_xs_types [[buffer(3)]],
    device const ReceptorAtom* receptor_atoms [[buffer(4)]],
    device const int* cell_offsets [[buffer(5)]],
    device const int* cell_atom_indices [[buffer(6)]],
    device const float2* precalc_smooth [[buffer(7)]],
    device float* out_grids [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int gx = int(gid.x);
    int gy = int(gid.y);
    int gz = int(gid.z);
    if (gx >= gp.dim_x || gy >= gp.dim_y || gz >= gp.dim_z) {
        return;
    }

    float3 pos = float3(
        fma(float(gx), gp.spacing, gp.origin_x),
        fma(float(gy), gp.spacing, gp.origin_y),
        fma(float(gz), gp.spacing, gp.origin_z)
    );

    int n_types = min(gp.num_active_types, MAX_ACTIVE_TYPES);
    float accum[MAX_ACTIVE_TYPES];
    int lig_types[MAX_ACTIVE_TYPES];
    for (int t = 0; t < n_types; ++t) {
        accum[t] = 0.0f;
        lig_types[t] = active_xs_types[t];
    }

    // Spatial cell lookup (cell_size >= cutoff = 8.0 A -> 3x3x3 neighborhood covers all atoms <= cutoff)
    int cx0 = int(floor((pos.x - cp.origin_x) * cp.inv_cell_size));
    int cy0 = int(floor((pos.y - cp.origin_y) * cp.inv_cell_size));
    int cz0 = int(floor((pos.z - cp.origin_z) * cp.inv_cell_size));

    int x_lo = max(0, cx0 - 1);
    int x_hi = min(cp.dim_x - 1, cx0 + 1);
    int y_lo = max(0, cy0 - 1);
    int y_hi = min(cp.dim_y - 1, cy0 + 1);
    int z_lo = max(0, cz0 - 1);
    int z_hi = min(cp.dim_z - 1, cz0 + 1);

    for (int cx = x_lo; cx <= x_hi; ++cx) {
        for (int cy = y_lo; cy <= y_hi; ++cy) {
            int row_base = (cx * cp.dim_y + cy) * cp.dim_z;
            for (int cz = z_lo; cz <= z_hi; ++cz) {
                int cell_id = row_base + cz;
                int start = cell_offsets[cell_id];
                int end = cell_offsets[cell_id + 1];
                for (int idx = start; idx < end; ++idx) {
                    ReceptorAtom ra = receptor_atoms[cell_atom_indices[idx]];
                    float3 diff = pos - float3(ra.x, ra.y, ra.z);
                    float r2 = dot(diff, diff);
                    if (r2 < gp.cutoff_sq) {
                        int rec_t = int(ra.xs_type);
                        for (int t = 0; t < n_types; ++t) {
                            int pair_idx = triangular_pair_idx(lig_types[t], rec_t, pp.num_types);
                            accum[t] += precalc_eval_fast(precalc_smooth, pp, pair_idx, r2);
                        }
                    }
                }
            }
        }
    }

    // Store in [type, x, y, z] layout (contiguous along z)
    int voxel_idx = (gx * gp.dim_y + gy) * gp.dim_z + gz;
    for (int t = 0; t < n_types; ++t) {
        // Apply Vina's grid energy cap (v = 1000.0) only if extremely repulsive?
        // AutoDock Vina cache::populate stores uncurled values directly (curl happens during evaluate).
        out_grids[t * gp.total_grid_points + voxel_idx] = accum[t];
    }
}

// ============================================================================
// Exact Trilinear Interpolation + Analytical Gradient (Vina grid::evaluate_aux)
// ============================================================================

inline float trilinear_eval_and_grad(
    device const float* grids,
    constant GridParams& gp,
    int grid_type_idx,
    float3 p,
    float v_curl,
    thread float3& out_grad
) {
    float penalty = 0.0f;
    float3 clamped = p;
    bool oob_x = false;
    bool oob_y = false;
    bool oob_z = false;
    float3 oob_grad = float3(0.0f);

    if (p.x < gp.origin_x) {
        penalty += gp.slope * (gp.origin_x - p.x);
        clamped.x = gp.origin_x;
        oob_x = true;
        oob_grad.x = -gp.slope;
    } else if (p.x > gp.max_x) {
        penalty += gp.slope * (p.x - gp.max_x);
        clamped.x = gp.max_x;
        oob_x = true;
        oob_grad.x = gp.slope;
    }

    if (p.y < gp.origin_y) {
        penalty += gp.slope * (gp.origin_y - p.y);
        clamped.y = gp.origin_y;
        oob_y = true;
        oob_grad.y = -gp.slope;
    } else if (p.y > gp.max_y) {
        penalty += gp.slope * (p.y - gp.max_y);
        clamped.y = gp.max_y;
        oob_y = true;
        oob_grad.y = gp.slope;
    }

    if (p.z < gp.origin_z) {
        penalty += gp.slope * (gp.origin_z - p.z);
        clamped.z = gp.origin_z;
        oob_z = true;
        oob_grad.z = -gp.slope;
    } else if (p.z > gp.max_z) {
        penalty += gp.slope * (p.z - gp.max_z);
        clamped.z = gp.max_z;
        oob_z = true;
        oob_grad.z = gp.slope;
    }

    float ux = (clamped.x - gp.origin_x) * gp.inv_spacing;
    float uy = (clamped.y - gp.origin_y) * gp.inv_spacing;
    float uz = (clamped.z - gp.origin_z) * gp.inv_spacing;

    int ix = clamp(int(ux), 0, gp.dim_x - 2);
    int iy = clamp(int(uy), 0, gp.dim_y - 2);
    int iz = clamp(int(uz), 0, gp.dim_z - 2);

    float fx = ux - float(ix);
    float fy = uy - float(iy);
    float fz = uz - float(iz);
    float mx = 1.0f - fx;
    float my = 1.0f - fy;
    float mz = 1.0f - fz;

    int base = grid_type_idx * gp.total_grid_points;
    int sy = gp.dim_z;
    int sx = gp.dim_y * gp.dim_z;
    int i000 = base + ix * sx + iy * sy + iz;

    float f000 = grids[i000];
    float f001 = grids[i000 + 1];
    float f010 = grids[i000 + sy];
    float f011 = grids[i000 + sy + 1];
    float f100 = grids[i000 + sx];
    float f101 = grids[i000 + sx + 1];
    float f110 = grids[i000 + sx + sy];
    float f111 = grids[i000 + sx + sy + 1];

    float e = f000 * mx * my * mz
            + f100 * fx * my * mz
            + f010 * mx * fy * mz
            + f110 * fx * fy * mz
            + f001 * mx * my * fz
            + f101 * fx * my * fz
            + f011 * mx * fy * fz
            + f111 * fx * fy * fz;

    float3 g = float3(
        ((f100 - f000) * my * mz + (f110 - f010) * fy * mz +
         (f101 - f001) * my * fz + (f111 - f011) * fy * fz) * gp.inv_spacing,
        ((f010 - f000) * mx * mz + (f110 - f100) * fx * mz +
         (f011 - f001) * mx * fz + (f111 - f101) * fx * fz) * gp.inv_spacing,
        ((f001 - f000) * mx * my + (f101 - f100) * fx * my +
         (f011 - f010) * mx * fy + (f111 - f110) * fx * fy) * gp.inv_spacing
    );

    // Apply Vina curl to grid energy & gradient before adding out-of-bounds penalty
    curl_energy_deriv(e, g, v_curl);

    if (oob_x) g.x = oob_grad.x;
    if (oob_y) g.y = oob_grad.y;
    if (oob_z) g.z = oob_grad.z;

    out_grad = g;
    return e + penalty;
}

// ============================================================================
// Exact Pairwise Non-Cache Evaluator (exact match to AutoDock Vina non_cache)
// Uses the resident receptor spatial cell list for zero trilinear grid bias.
// ============================================================================

inline float non_cache_eval_and_grad(
    constant GridParams& gp,
    constant CellListParams& cp,
    constant PrecalcParams& pp,
    device const ReceptorAtom* receptor_atoms,
    device const int* cell_offsets,
    device const int* cell_atom_indices,
    device const float2* precalc_smooth,
    int lig_xs_type,
    float3 p,
    float v_curl,
    thread float3& out_grad
) {
    float penalty = 0.0f;
    float3 oob_grad = float3(0.0f);

    if (p.x < gp.origin_x) {
        penalty += gp.slope * (gp.origin_x - p.x);
        oob_grad.x = -gp.slope;
    } else if (p.x > gp.max_x) {
        penalty += gp.slope * (p.x - gp.max_x);
        oob_grad.x = gp.slope;
    }

    if (p.y < gp.origin_y) {
        penalty += gp.slope * (gp.origin_y - p.y);
        oob_grad.y = -gp.slope;
    } else if (p.y > gp.max_y) {
        penalty += gp.slope * (p.y - gp.max_y);
        oob_grad.y = gp.slope;
    }

    if (p.z < gp.origin_z) {
        penalty += gp.slope * (gp.origin_z - p.z);
        oob_grad.z = -gp.slope;
    } else if (p.z > gp.max_z) {
        penalty += gp.slope * (p.z - gp.max_z);
        oob_grad.z = gp.slope;
    }

    float e = 0.0f;
    float3 g = float3(0.0f);

    int cx0 = int(floor((p.x - cp.origin_x) * cp.inv_cell_size));
    int cy0 = int(floor((p.y - cp.origin_y) * cp.inv_cell_size));
    int cz0 = int(floor((p.z - cp.origin_z) * cp.inv_cell_size));

    int x_lo = max(0, cx0 - 1);
    int x_hi = min(cp.dim_x - 1, cx0 + 1);
    int y_lo = max(0, cy0 - 1);
    int y_hi = min(cp.dim_y - 1, cy0 + 1);
    int z_lo = max(0, cz0 - 1);
    int z_hi = min(cp.dim_z - 1, cz0 + 1);

    for (int cx = x_lo; cx <= x_hi; ++cx) {
        for (int cy = y_lo; cy <= y_hi; ++cy) {
            int row_base = (cx * cp.dim_y + cy) * cp.dim_z;
            for (int cz = z_lo; cz <= z_hi; ++cz) {
                int cell_id = row_base + cz;
                int start = cell_offsets[cell_id];
                int end = cell_offsets[cell_id + 1];
                for (int idx = start; idx < end; ++idx) {
                    ReceptorAtom ra = receptor_atoms[cell_atom_indices[idx]];
                    float3 diff = p - float3(ra.x, ra.y, ra.z);
                    float r2 = dot(diff, diff);
                    if (r2 < pp.cutoff_sq) {
                        int pair_idx = triangular_pair_idx(lig_xs_type, int(ra.xs_type), pp.num_types);
                        float2 ed = precalc_eval_deriv(precalc_smooth, pp, pair_idx, r2);
                        float ep = ed.x;
                        float3 gp_atom = ed.y * diff;
                        curl_energy_deriv(ep, gp_atom, v_curl);
                        e += ep;
                        g += gp_atom;
                    }
                }
            }
        }
    }

    out_grad = g + oob_grad;
    return e + penalty;
}

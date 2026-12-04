#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Shared Host/Device POD Structures (16-byte aligned, matches cpp/gpu_types.h)
// ============================================================================

constant bool FC_HAS_SOLV_Q [[function_constant(0)]];
constant bool FC_HAS_ELEC   [[function_constant(1)]];
constant int TYPE_TILE = 19;  // 1-pass for Vina/Vinardo (<=19 types), tiled for SMINA (>19)

struct ReceptorAtom {
    float x;
    float y;
    float z;
    uint xs_type;
};

struct GridParams {
    float origin_x;
    float origin_y;
    float origin_z;
    float spacing;

    int dim_x;
    int dim_y;
    int dim_z;
    int num_active_types;

    float max_x;
    float max_y;
    float max_z;
    float inv_spacing;

    float slope;
    float cutoff_sq;
    int total_grid_points;
    int extra_grid_channels;
};

struct CellListParams {
    float origin_x;
    float origin_y;
    float origin_z;
    float inv_cell_size;

    int dim_x;
    int dim_y;
    int dim_z;
    int num_receptor_atoms;
};

struct PrecalcParams {
    int num_types;
    int num_bins;
    float factor;
    float cutoff_sq;
};

struct ChargeScoringParams {
    float solv_weight_q;
    float solv_inv_4sigma2;
    float solv_cutoff_sq;
    uint elec_order;

    float elec_weight;
    float elec_cap;
    float elec_cutoff_sq;
    uint intra_has_charge;

    uint flags;
    float pad0;
    float pad1;
    float pad2;
};

struct LigandAtom {
    float rel_x;
    float rel_y;
    float rel_z;
    int node_idx;

    int grid_type_idx;
    int xs_type;
    uint flags;
    float charge;
};

struct TorsionNode {
    float axis_origin_x;
    float axis_origin_y;
    float axis_origin_z;
    int parent_idx;

    float axis_dir_x;
    float axis_dir_y;
    float axis_dir_z;
    int torsion_idx;

    int atom_begin;
    int atom_end;
    int pad0;
    int pad1;
};

struct IntraPair {
    int atom_i;
    int atom_j;
    int pair_type_idx;
    int pad0;
};

struct LigandDescriptor {
    int atom_offset;
    int num_atoms;
    int node_offset;
    int num_nodes;

    int intra_offset;
    int num_intra;
    int num_torsions;
    float gyration_radius;
};

struct ScorePosesParams {
    uint num_poses;
    uint pose_stride;
    uint grad_stride;
    uint max_atoms;

    uint max_nodes;
    float v_curl;
    uint use_non_cache;
    uint pad1;
};

constant uint OPT_BFGS = 0u;
constant uint OPT_RILC_BFGS = 1u;
constant uint OPT_LBFGS = 2u;

struct SearchParams {
    float box_min_x;
    float box_min_y;
    float box_min_z;
    float temperature;

    float box_max_x;
    float box_max_y;
    float box_max_z;
    float mutation_amplitude;

    uint total_chains;
    uint steps_per_chunk;
    uint chunk_index;
    uint max_bfgs_iters;

    uint seed;
    uint optimizer_mode;
    uint pose_stride;
    uint bfgs_stride;

    uint max_atoms;
    uint max_nodes;
    uint max_torsions;
    uint flags;
};

// ============================================================================
// Deterministic PCG32 RNG (stateless seed from (seed, stream_id))
// ============================================================================

struct PcgRng {
    ulong state;
    ulong inc;
};

inline ulong splitmix64(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31);
}

inline uint pcg_next(thread PcgRng& rng) {
    ulong oldstate = rng.state;
    rng.state = oldstate * 6364136223846793005ul + rng.inc;
    uint xorshifted = uint(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint rot = uint(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

inline PcgRng pcg_init(uint seed, uint stream_id) {
    PcgRng rng;
    ulong s0 = splitmix64((ulong(seed) << 32) | ulong(stream_id));
    ulong s1 = splitmix64(s0 ^ 0xda3e39cb94b95bdbul);
    rng.state = 0ul;
    rng.inc = (s1 << 1u) | 1ul;
    pcg_next(rng);
    rng.state += s0;
    pcg_next(rng);
    return rng;
}

inline float rng_uniform01(thread PcgRng& rng) {
    // 24-bit uniform float in [0, 1)
    return float(pcg_next(rng) >> 8) * (1.0f / 16777216.0f);
}

inline float rng_uniform(thread PcgRng& rng, float lo, float hi) {
    return fma(rng_uniform01(rng), hi - lo, lo);
}

inline float3 rng_in_sphere(thread PcgRng& rng) {
    // Uniform point in unit ball (rejection sampling, expected ~1.9 draws)
    for (int tries = 0; tries < 32; ++tries) {
        float3 v = float3(
            rng_uniform(rng, -1.0f, 1.0f),
            rng_uniform(rng, -1.0f, 1.0f),
            rng_uniform(rng, -1.0f, 1.0f)
        );
        if (dot(v, v) <= 1.0f) {
            return v;
        }
    }
    return float3(0.0f);
}

inline float4 rng_unit_quat(thread PcgRng& rng) {
    // Shoemake uniform random unit quaternion on SO(3), convention (w, x, y, z)
    float u1 = rng_uniform01(rng);
    float u2 = rng_uniform01(rng) * 6.283185307179586f;
    float u3 = rng_uniform01(rng) * 6.283185307179586f;
    float r1 = sqrt(max(0.0f, 1.0f - u1));
    float r2 = sqrt(max(0.0f, u1));
    return normalize(float4(r2 * cos(u3), r1 * sin(u2), r1 * cos(u2), r2 * sin(u3)));
}

// ============================================================================
// Quaternion & Rodrigues Rotation Helpers (scalar-first: q = (w, x, y, z))
// ============================================================================

inline float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

inline float3 quat_rotate(float4 q, float3 v) {
    float3 u = q.yzw;
    float3 t = 2.0f * cross(u, v);
    return v + q.x * t + cross(u, t);
}

inline float4 quat_from_angle_axis(float3 axis_unit, float angle) {
    float half_a = 0.5f * angle;
    float s = sin(half_a);
    float c = cos(half_a);
    return float4(c, axis_unit.x * s, axis_unit.y * s, axis_unit.z * s);
}

inline float4 quat_increment(float4 q, float3 rot_vec) {
    // Exact match to AutoDock Vina quaternion_increment: world-frame left-multiplication
    float angle = length(rot_vec);
    if (angle > 1e-7f) {
        float4 dq = quat_from_angle_axis(rot_vec / angle, angle);
        q = quat_mul(dq, q);
        q = normalize(q);
    }
    return q;
}

// ============================================================================
// Pairwise PrecalcTable Helpers (exact match to Vina precalculate_element)
// ============================================================================

inline int triangular_pair_idx(int t1, int t2, int num_types) {
    int a = min(t1, t2);
    int b = max(t1, t2);
    return a * num_types - ((a * (a - 1)) >> 1) + (b - a);
}

inline float2 precalc_eval_deriv(
    device const float2* smooth_table,
    constant PrecalcParams& pp,
    int pair_idx,
    float r2
) {
    if (r2 >= pp.cutoff_sq) {
        return float2(0.0f, 0.0f);
    }
    float u = pp.factor * r2;
    int i1 = int(u);
    float rem = u - float(i1);
    int base = pair_idx * pp.num_bins;
    float2 p1 = smooth_table[base + i1];
    float2 p2 = smooth_table[base + i1 + 1];
    return p1 + rem * (p2 - p1);
}

inline float precalc_eval_fast(
    device const float2* smooth_table,
    constant PrecalcParams& pp,
    int pair_idx,
    float r2
) {
    if (r2 >= pp.cutoff_sq) {
        return 0.0f;
    }
    int i = int(pp.factor * r2);
    int base = pair_idx * pp.num_bins;
    return 0.5f * (smooth_table[base + i].x + smooth_table[base + i + 1].x);
}

inline void curl_energy_deriv(thread float& e, thread float3& deriv, float v) {
    if (e > 0.0f && v < 1e20f) {
        float tmp = v / (v + e);
        e *= tmp;
        deriv *= (tmp * tmp);
    }
}

// ============================================================================
// Charge-Dependent SMINA Scoring Helpers (ad4_solvation |q| & electrostatic)
// Guarded at call sites by FC_HAS_SOLV_Q / FC_HAS_ELEC function constants.
// ============================================================================

inline void solv_q_pair_eval_deriv(
    float q_l,
    float v_l,
    float q_r,
    float v_r,
    float r2,
    float3 diff,
    constant ChargeScoringParams& csp,
    thread float& e,
    thread float3& g
) {
    if (r2 < csp.solv_cutoff_sq) {
        float coeff = csp.solv_weight_q * fma(fabs(q_l), v_r, fabs(q_r) * v_l);
        if (coeff != 0.0f) {
            float ep = coeff * exp(-r2 * csp.solv_inv_4sigma2);
            e += ep;
            g += (-2.0f * csp.solv_inv_4sigma2 * ep) * diff;
        }
    }
}

inline float elec_radial_pow(float r2, uint order) {
    if (order == 1u) {
        return sqrt(r2);
    }
    if (order == 2u) {
        return r2;
    }
    return pow(r2, 0.5f * float(order));
}

inline float elec_grid_potential(
    float q_r,
    float r2,
    constant ChargeScoringParams& csp
) {
    if (q_r == 0.0f) {
        return 0.0f;
    }
    float r_pow = elec_radial_pow(r2, csp.elec_order);
    float radial = (r_pow <= 1e-6f || (csp.elec_cap > 0.0f && r_pow * csp.elec_cap <= 1.0f))
                 ? csp.elec_cap
                 : (1.0f / r_pow);
    return csp.elec_weight * q_r * radial;
}

inline void elec_pair_eval_deriv(
    float q_l,
    float q_r,
    float r2,
    float3 diff,
    constant ChargeScoringParams& csp,
    thread float& e,
    thread float3& g
) {
    if (r2 < csp.elec_cutoff_sq) {
        float wqq = csp.elec_weight * q_l * q_r;
        if (wqq == 0.0f) {
            return;
        }
        float r_pow = elec_radial_pow(r2, csp.elec_order);
        if (r_pow <= 1e-6f || (csp.elec_cap > 0.0f && r_pow * csp.elec_cap <= 1.0f)) {
            e += wqq * csp.elec_cap;
        } else {
            float ep = wqq / r_pow;
            e += ep;
            g += (-float(csp.elec_order) * ep / r2) * diff;
        }
    }
}

// ============================================================================
// Phase 2 Smoke-Test Kernel
// ============================================================================

struct SmokeParams {
    float scale;
    float bias;
    uint count;
    uint pad;
};

kernel void smoke_scale_add(
    device float* data [[buffer(0)]],
    constant SmokeParams& params [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        data[gid] = fma(data[gid], params.scale, params.bias);
    }
}

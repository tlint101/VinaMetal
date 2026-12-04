#pragma once

#include <cstdint>

namespace vina_metal {

// All structs are explicitly 16-byte aligned and layout-matched with shaders/common.metal.

struct alignas(16) ReceptorAtom {
    float x;
    float y;
    float z;
    uint32_t xs_type;
};
static_assert(sizeof(ReceptorAtom) == 16, "ReceptorAtom size mismatch");

struct alignas(16) GridParams {
    float origin_x;
    float origin_y;
    float origin_z;
    float spacing;

    int32_t dim_x;
    int32_t dim_y;
    int32_t dim_z;
    int32_t num_active_types;

    float max_x;
    float max_y;
    float max_z;
    float inv_spacing;

    float slope;
    float cutoff_sq;
    int32_t total_grid_points;
    int32_t extra_grid_channels;  // 0, 1, or 2 (d_grid and/or e_grid appended after type grids)
};
static_assert(sizeof(GridParams) == 64, "GridParams size mismatch");

struct alignas(16) CellListParams {
    float origin_x;
    float origin_y;
    float origin_z;
    float inv_cell_size;

    int32_t dim_x;
    int32_t dim_y;
    int32_t dim_z;
    int32_t num_receptor_atoms;
};
static_assert(sizeof(CellListParams) == 32, "CellListParams size mismatch");

struct alignas(16) PrecalcParams {
    int32_t num_types;
    int32_t num_bins;
    float factor;
    float cutoff_sq;
};
static_assert(sizeof(PrecalcParams) == 16, "PrecalcParams size mismatch");

struct alignas(16) ChargeScoringParams {
    float solv_weight_q;       // w_solv * (s/q)
    float solv_inv_4sigma2;    // 1.0f / (4.0f * sigma * sigma) [ad4: 3.5, dkoes: 3.6]
    float solv_cutoff_sq;      // solvation cutoff^2 (e.g. 64.0f)
    uint32_t elec_order;       // 0=off, 1=q1*q2*min(cap,1/r), 2=q1*q2*min(cap,1/r^2)

    float elec_weight;         // w_elec (scale=1.0, NO 332.0; ad4_scoring: 0.1465f)
    float elec_cap;            // radial cap ^ applied to 1/r^i before q1*q2 (100.0f)
    float elec_cutoff_sq;      // electrostatic cutoff^2 (e.g. 64.0f)
    uint32_t intra_has_charge; // bit 0: solv_q in intra, bit 1: elec in intra

    uint32_t flags;            // bit 0: has_solv_q, bit 1: has_elec
    float pad0;
    float pad1;
    float pad2;
};
static_assert(sizeof(ChargeScoringParams) == 48, "ChargeScoringParams size mismatch");

struct alignas(16) LigandAtom {
    float rel_x;
    float rel_y;
    float rel_z;
    int32_t node_idx;

    int32_t grid_type_idx;  // Index into active affinity grid maps, or -1 for H/ignored
    int32_t xs_type;        // Active taxonomy atom type [0..num_types-1], or -1 for H/ignored
    uint32_t flags;
    float charge;           // Partial charge q (0.0f for charge-free scoring functions)
};
static_assert(sizeof(LigandAtom) == 32, "LigandAtom size mismatch");

struct alignas(16) TorsionNode {
    float axis_origin_x;
    float axis_origin_y;
    float axis_origin_z;
    int32_t parent_idx;     // -1 for root node (node 0)

    float axis_dir_x;
    float axis_dir_y;
    float axis_dir_z;
    int32_t torsion_idx;    // -1 for root node (node 0), else [0..num_torsions-1]

    int32_t atom_begin;
    int32_t atom_end;
    int32_t pad0;
    int32_t pad1;
};
static_assert(sizeof(TorsionNode) == 48, "TorsionNode size mismatch");

struct alignas(16) IntraPair {
    int32_t atom_i;
    int32_t atom_j;
    int32_t pair_type_idx;  // Triangular index into PrecalcTable
    int32_t pad0;
};
static_assert(sizeof(IntraPair) == 16, "IntraPair size mismatch");

struct alignas(16) LigandDescriptor {
    int32_t atom_offset;
    int32_t num_atoms;
    int32_t node_offset;
    int32_t num_nodes;

    int32_t intra_offset;
    int32_t num_intra;
    int32_t num_torsions;
    float gyration_radius;
};
static_assert(sizeof(LigandDescriptor) == 32, "LigandDescriptor size mismatch");

struct alignas(16) ScorePosesParams {
    uint32_t num_poses;
    uint32_t pose_stride;
    uint32_t grad_stride;
    uint32_t max_atoms;

    uint32_t max_nodes;
    float v_curl;
    uint32_t use_non_cache;     // 0 = trilinear grid, 1 = exact non_cache pairwise
    uint32_t pad1;
};
static_assert(sizeof(ScorePosesParams) == 32, "ScorePosesParams size mismatch");

// Optimizer mode values matching shaders/docking.metal
enum OptimizerMode : uint32_t {
    OPT_BFGS = 0,
    OPT_RILC_BFGS = 1,
    OPT_LBFGS = 2,
};

struct alignas(16) SearchParams {
    float box_min_x;
    float box_min_y;
    float box_min_z;
    float temperature;

    float box_max_x;
    float box_max_y;
    float box_max_z;
    float mutation_amplitude;

    uint32_t total_chains;
    uint32_t steps_per_chunk;
    uint32_t chunk_index;
    uint32_t max_bfgs_iters;

    uint32_t seed;
    uint32_t optimizer_mode;
    uint32_t pose_stride;       // Floats per pose: 7 + max_torsions
    uint32_t bfgs_stride;       // Floats per chain in scratch_bfgs

    uint32_t max_atoms;
    uint32_t max_nodes;
    uint32_t max_torsions;
    uint32_t flags;             // bit 0: init_random_pose, bit 1: local_only
};
static_assert(sizeof(SearchParams) == 80, "SearchParams size mismatch");

}  // namespace vina_metal

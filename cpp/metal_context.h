#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu_types.h"

namespace vina_metal {

struct DeviceInfo {
    std::string name;
    uint64_t recommended_max_working_set_size = 0;
    uint64_t max_buffer_length = 0;
    uint32_t max_threads_per_threadgroup = 0;
    bool has_unified_memory = false;
    bool archive_cache_hit = false;
};

class MetalContext {
public:
    explicit MetalContext(const std::string& shader_dir = "",
                          const std::string& cache_dir = "");
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    DeviceInfo device_info() const;

    bool compile_source(const std::string& msl_source,
                        const std::vector<std::string>& kernel_names);

    void smoke_scale_add(float* data, size_t count, float scale, float bias);

    // Kernel 1: Compute 3D affinity grids (+ optional d_grid/e_grid) on GPU and retain resident buffers
    void build_affinity_grids(
        const GridParams& grid_params,
        const CellListParams& cell_params,
        const PrecalcParams& precalc_params,
        const int32_t* active_xs_types,
        size_t num_active_types,
        const ReceptorAtom* receptor_atoms,
        size_t num_receptor_atoms,
        const int32_t* cell_offsets,
        size_t num_cell_offsets,
        const int32_t* cell_atom_indices,
        size_t num_cell_indices,
        const float* precalc_smooth,
        size_t precalc_smooth_floats,
        float* out_grids,
        size_t out_grids_floats,
        const ChargeScoringParams& charge_params = ChargeScoringParams{},
        const float* rec_charges = nullptr,
        size_t num_rec_charges = 0,
        const float* atom_volumes = nullptr,
        size_t num_atom_volumes = 0
    );

    // Kernel 2a: Evaluate single-point (e_inter, e_intra), analytical gradients, and 3D world coords
    void score_poses(
        const LigandDescriptor* descs,
        size_t num_ligands,
        const int32_t* pose_ligand_ids,
        size_t num_poses,
        const LigandAtom* atoms,
        size_t num_atoms,
        const TorsionNode* nodes,
        size_t num_nodes,
        const IntraPair* intra_pairs,
        size_t num_intra,
        const float* poses,
        uint32_t pose_stride,
        uint32_t grad_stride,
        uint32_t max_atoms,
        uint32_t max_nodes,
        float v_curl,
        bool use_non_cache,
        float* out_energies,   // [num_poses * 2] -> (e_inter, e_intra)
        float* out_grads,      // [num_poses * grad_stride]
        float* out_coords      // [num_poses * max_atoms * 3]
    );

    // Kernel 2b: Chunked parallel Monte Carlo + BFGS / RILC-BFGS / L-BFGS (single or batch)
    void run_docking_chunks(
        const LigandDescriptor* descs,
        size_t num_ligands,
        const int32_t* chain_ligand_ids,
        size_t total_chains,
        const LigandAtom* atoms,
        size_t num_atoms,
        const TorsionNode* nodes,
        size_t num_nodes,
        const IntraPair* intra_pairs,
        size_t num_intra,
        SearchParams base_params,
        uint32_t num_chunks,
        float* inout_poses,    // [total_chains * pose_stride] (in for local_only/warm, out = best_poses)
        float* out_energies    // [total_chains * 2] (best_e_inter, best_e_intra)
    );

    bool has_affinity_grids() const;
    size_t affinity_grid_floats() const;
    uint32_t active_charge_variant() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vina_metal

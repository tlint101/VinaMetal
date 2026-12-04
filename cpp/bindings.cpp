#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <stdexcept>
#include <vector>

#include "gpu_types.h"
#include "metal_context.h"

namespace nb = nanobind;
using namespace vina_metal;

namespace {

using F32_1D = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32_2D = nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F32_3D = nb::ndarray<float, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using I32_1D = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32_2D = nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

std::vector<LigandDescriptor> pack_descriptors(
    const I32_2D& desc_int,   // (N_lig, 7): atom_off, num_atoms, node_off, num_nodes, intra_off, num_intra, num_tors
    const F32_1D& gyrations   // (N_lig,)
) {
    size_t n = desc_int.shape(0);
    if (desc_int.shape(1) != 7 || gyrations.shape(0) != n) {
        throw std::invalid_argument("desc_int must be (N, 7) and gyrations must be (N,).");
    }
    std::vector<LigandDescriptor> out(n);
    const int32_t* di = desc_int.data();
    const float* gy = gyrations.data();
    for (size_t i = 0; i < n; ++i) {
        out[i].atom_offset = di[i * 7 + 0];
        out[i].num_atoms = di[i * 7 + 1];
        out[i].node_offset = di[i * 7 + 2];
        out[i].num_nodes = di[i * 7 + 3];
        out[i].intra_offset = di[i * 7 + 4];
        out[i].num_intra = di[i * 7 + 5];
        out[i].num_torsions = di[i * 7 + 6];
        out[i].gyration_radius = gy[i];
    }
    return out;
}

std::vector<LigandAtom> pack_ligand_atoms(
    const F32_2D& rel_coords,  // (N_atoms, 3)
    const I32_2D& atom_meta,   // (N_atoms, 3): node_idx, grid_type_idx, xs_type
    const std::optional<F32_1D>& atom_charges = std::nullopt
) {
    size_t n = rel_coords.shape(0);
    if (rel_coords.shape(1) != 3 || atom_meta.shape(0) != n || atom_meta.shape(1) != 3) {
        throw std::invalid_argument("rel_coords must be (N, 3) and atom_meta must be (N, 3).");
    }
    const float* ch = nullptr;
    if (atom_charges.has_value() && atom_charges->shape(0) > 0) {
        if (atom_charges->shape(0) != n) {
            throw std::invalid_argument("atom_charges length must match rel_coords rows.");
        }
        ch = atom_charges->data();
    }
    std::vector<LigandAtom> out(n);
    const float* rc = rel_coords.data();
    const int32_t* am = atom_meta.data();
    for (size_t i = 0; i < n; ++i) {
        out[i].rel_x = rc[i * 3 + 0];
        out[i].rel_y = rc[i * 3 + 1];
        out[i].rel_z = rc[i * 3 + 2];
        out[i].node_idx = am[i * 3 + 0];
        out[i].grid_type_idx = am[i * 3 + 1];
        out[i].xs_type = am[i * 3 + 2];
        out[i].flags = 0u;
        out[i].charge = ch ? ch[i] : 0.0f;
    }
    return out;
}

std::vector<TorsionNode> pack_torsion_nodes(
    const F32_2D& node_geom,   // (N_nodes, 6): axis_origin(3), axis_dir(3)
    const I32_2D& node_meta    // (N_nodes, 4): parent_idx, torsion_idx, atom_begin, atom_end
) {
    size_t n = node_geom.shape(0);
    if (node_geom.shape(1) != 6 || node_meta.shape(0) != n || node_meta.shape(1) != 4) {
        throw std::invalid_argument("node_geom must be (N, 6) and node_meta must be (N, 4).");
    }
    std::vector<TorsionNode> out(n);
    const float* ng = node_geom.data();
    const int32_t* nm = node_meta.data();
    for (size_t i = 0; i < n; ++i) {
        out[i].axis_origin_x = ng[i * 6 + 0];
        out[i].axis_origin_y = ng[i * 6 + 1];
        out[i].axis_origin_z = ng[i * 6 + 2];
        out[i].axis_dir_x = ng[i * 6 + 3];
        out[i].axis_dir_y = ng[i * 6 + 4];
        out[i].axis_dir_z = ng[i * 6 + 5];
        out[i].parent_idx = nm[i * 4 + 0];
        out[i].torsion_idx = nm[i * 4 + 1];
        out[i].atom_begin = nm[i * 4 + 2];
        out[i].atom_end = nm[i * 4 + 3];
        out[i].pad0 = 0;
        out[i].pad1 = 0;
    }
    return out;
}

std::vector<IntraPair> pack_intra_pairs(const I32_2D& intra) {
    size_t n = intra.shape(0);
    if (n > 0 && intra.shape(1) != 3) {
        throw std::invalid_argument("intra_pairs must be (N, 3).");
    }
    std::vector<IntraPair> out(n);
    const int32_t* p = intra.data();
    for (size_t i = 0; i < n; ++i) {
        out[i].atom_i = p[i * 3 + 0];
        out[i].atom_j = p[i * 3 + 1];
        out[i].pair_type_idx = p[i * 3 + 2];
        out[i].pad0 = 0;
    }
    return out;
}

}  // namespace

NB_MODULE(_metal_core, m) {
    m.doc() = "Native Apple Metal backend for vina-metal";

    nb::class_<DeviceInfo>(m, "DeviceInfo")
        .def_ro("name", &DeviceInfo::name)
        .def_ro("recommended_max_working_set_size", &DeviceInfo::recommended_max_working_set_size)
        .def_ro("max_buffer_length", &DeviceInfo::max_buffer_length)
        .def_ro("max_threads_per_threadgroup", &DeviceInfo::max_threads_per_threadgroup)
        .def_ro("has_unified_memory", &DeviceInfo::has_unified_memory)
        .def_ro("archive_cache_hit", &DeviceInfo::archive_cache_hit);

    nb::class_<MetalContext>(m, "MetalContext")
        .def(nb::init<const std::string&, const std::string&>(),
             nb::arg("shader_dir") = "",
             nb::arg("cache_dir") = "")
        .def("device_info", &MetalContext::device_info)
        .def("has_affinity_grids", &MetalContext::has_affinity_grids)
        .def(
            "smoke_scale_add",
            [](MetalContext& self, F32_1D arr, float scale, float bias) {
                self.smoke_scale_add(arr.data(), arr.shape(0), scale, bias);
            },
            nb::arg("data"), nb::arg("scale"), nb::arg("bias")
        )
        .def(
            "build_affinity_grids",
            [](MetalContext& self,
               std::tuple<float, float, float> origin,
               std::tuple<int32_t, int32_t, int32_t> dims,
               float spacing,
               float slope,
               float cutoff_sq,
               std::tuple<float, float, float> cell_origin,
               std::tuple<int32_t, int32_t, int32_t> cell_dims,
               float cell_size,
               int32_t num_types,
               int32_t num_bins,
               float factor,
               I32_1D active_xs_types,
               F32_2D rec_coords,
               I32_1D rec_xs_types,
               I32_1D cell_offsets,
               I32_1D cell_atom_indices,
               F32_1D precalc_smooth,
               F32_1D out_grids,
               std::optional<F32_1D> rec_charges,
               std::optional<F32_1D> atom_volumes,
               float solv_weight_q,
               float solv_inv_4sigma2,
               float elec_weight,
               float elec_cap,
               uint32_t charge_flags) {
                size_t n_rec = rec_coords.shape(0);
                if (rec_coords.shape(1) != 3 || rec_xs_types.shape(0) != n_rec) {
                    throw std::invalid_argument("rec_coords must be (N, 3) matching rec_xs_types.");
                }
                auto [ox, oy, oz] = origin;
                auto [dx, dy, dz] = dims;
                if (dx < 2 || dy < 2 || dz < 2) {
                    throw std::invalid_argument("dims must be >= 2 on every axis for trilinear interpolation.");
                }
                if (spacing <= 0.0f || cell_size <= 0.0f) {
                    throw std::invalid_argument("spacing and cell_size must be > 0.");
                }
                int32_t n_active = static_cast<int32_t>(active_xs_types.shape(0));
                if (n_active <= 0) {
                    throw std::invalid_argument("active_xs_types cannot be empty.");
                }

                std::vector<ReceptorAtom> rec_atoms(n_rec);
                const float* rc = rec_coords.data();
                const int32_t* rt = rec_xs_types.data();
                for (size_t i = 0; i < n_rec; ++i) {
                    rec_atoms[i].x = rc[i * 3 + 0];
                    rec_atoms[i].y = rc[i * 3 + 1];
                    rec_atoms[i].z = rc[i * 3 + 2];
                    rec_atoms[i].xs_type = static_cast<uint32_t>(rt[i]);
                }

                int32_t total_pts = dx * dy * dz;
                int32_t extra_channels = ((charge_flags & 1u) ? 1 : 0) + ((charge_flags & 2u) ? 1 : 0);

                GridParams gp{};
                gp.origin_x = ox;
                gp.origin_y = oy;
                gp.origin_z = oz;
                gp.spacing = spacing;
                gp.dim_x = dx;
                gp.dim_y = dy;
                gp.dim_z = dz;
                gp.num_active_types = n_active;
                gp.max_x = ox + static_cast<float>(dx - 1) * spacing;
                gp.max_y = oy + static_cast<float>(dy - 1) * spacing;
                gp.max_z = oz + static_cast<float>(dz - 1) * spacing;
                gp.inv_spacing = 1.0f / spacing;
                gp.slope = slope;
                gp.cutoff_sq = cutoff_sq;
                gp.total_grid_points = total_pts;
                gp.pad0 = 0;

                auto [cox, coy, coz] = cell_origin;
                auto [cdx, cdy, cdz] = cell_dims;
                CellListParams cp{};
                cp.origin_x = cox;
                cp.origin_y = coy;
                cp.origin_z = coz;
                cp.inv_cell_size = 1.0f / cell_size;
                cp.dim_x = cdx;
                cp.dim_y = cdy;
                cp.dim_z = cdz;
                cp.num_receptor_atoms = static_cast<int32_t>(n_rec);

                PrecalcParams pp{};
                pp.num_types = num_types;
                pp.num_bins = num_bins;
                pp.factor = factor;
                pp.cutoff_sq = cutoff_sq;

                ChargeScoringParams csp{};
                csp.solv_weight_q = solv_weight_q;
                csp.solv_inv_4sigma2 = solv_inv_4sigma2;
                csp.elec_weight = elec_weight;
                csp.elec_cap = elec_cap;

                const size_t type_out = static_cast<size_t>(n_active) * static_cast<size_t>(total_pts);
                const size_t full_out =
                    static_cast<size_t>(n_active + extra_channels) * static_cast<size_t>(total_pts);
                float* out_ptr = nullptr;
                size_t out_copy_floats = 0;
                if (out_grids.shape(0) == type_out || out_grids.shape(0) == full_out) {
                    out_ptr = out_grids.data();
                    out_copy_floats = out_grids.shape(0);
                } else if (out_grids.shape(0) != 0) {
                    throw std::invalid_argument(
                        "out_grids length must be 0, num_active_types*total_pts, or "
                        "(num_active_types+extra_channels)*total_pts."
                    );
                }

                const float* rec_q_ptr =
                    (rec_charges.has_value() && rec_charges->shape(0) > 0) ? rec_charges->data() : nullptr;
                const size_t rec_q_len = rec_charges.has_value() ? rec_charges->shape(0) : 0;
                const float* vol_ptr =
                    (atom_volumes.has_value() && atom_volumes->shape(0) > 0) ? atom_volumes->data() : nullptr;
                const size_t vol_len = atom_volumes.has_value() ? atom_volumes->shape(0) : 0;

                self.build_affinity_grids(
                    gp, cp, pp,
                    active_xs_types.data(), active_xs_types.shape(0),
                    rec_atoms.data(), rec_atoms.size(),
                    cell_offsets.data(), cell_offsets.shape(0),
                    cell_atom_indices.data(), cell_atom_indices.shape(0),
                    precalc_smooth.data(), precalc_smooth.shape(0),
                    out_ptr, out_copy_floats,
                    csp, charge_flags, rec_q_ptr, rec_q_len, vol_ptr, vol_len
                );
            },
            nb::arg("origin"),
            nb::arg("dims"),
            nb::arg("spacing"),
            nb::arg("slope"),
            nb::arg("cutoff_sq"),
            nb::arg("cell_origin"),
            nb::arg("cell_dims"),
            nb::arg("cell_size"),
            nb::arg("num_types"),
            nb::arg("num_bins"),
            nb::arg("factor"),
            nb::arg("active_xs_types"),
            nb::arg("rec_coords"),
            nb::arg("rec_xs_types"),
            nb::arg("cell_offsets"),
            nb::arg("cell_atom_indices"),
            nb::arg("precalc_smooth"),
            nb::arg("out_grids"),
            nb::arg("rec_charges") = nb::none(),
            nb::arg("atom_volumes") = nb::none(),
            nb::arg("solv_weight_q") = 0.0f,
            nb::arg("solv_inv_4sigma2") = 0.0f,
            nb::arg("elec_weight") = 0.0f,
            nb::arg("elec_cap") = 100.0f,
            nb::arg("charge_flags") = 0u
        )
        .def(
            "score_poses",
            [](MetalContext& self,
               I32_2D desc_int,
               F32_1D gyrations,
               I32_1D pose_ligand_ids,
               F32_2D rel_coords,
               I32_2D atom_meta,
               F32_2D node_geom,
               I32_2D node_meta,
               I32_2D intra_pairs,
               F32_2D poses,
               uint32_t max_atoms,
               uint32_t max_nodes,
               float v_curl,
               bool use_non_cache,
               F32_2D out_energies,
               F32_2D out_grads,
               F32_3D out_coords,
               std::optional<F32_1D> atom_charges) {
                auto descs = pack_descriptors(desc_int, gyrations);
                auto atoms = pack_ligand_atoms(rel_coords, atom_meta, atom_charges);
                auto nodes = pack_torsion_nodes(node_geom, node_meta);
                auto intra = pack_intra_pairs(intra_pairs);

                size_t num_poses = poses.shape(0);
                if (pose_ligand_ids.shape(0) != num_poses) {
                    throw std::invalid_argument("pose_ligand_ids length must match poses rows.");
                }
                if (out_energies.shape(0) != num_poses || out_energies.shape(1) != 2) {
                    throw std::invalid_argument("out_energies must have shape (num_poses, 2).");
                }
                if (out_grads.shape(0) != num_poses) {
                    throw std::invalid_argument("out_grads row count must match poses rows.");
                }
                if (out_coords.shape(0) != num_poses || out_coords.shape(1) != max_atoms || out_coords.shape(2) != 3) {
                    throw std::invalid_argument("out_coords must have shape (num_poses, max_atoms, 3).");
                }
                uint32_t pose_stride = static_cast<uint32_t>(poses.shape(1));
                uint32_t grad_stride = static_cast<uint32_t>(out_grads.shape(1));

                self.score_poses(
                    descs.data(), descs.size(),
                    pose_ligand_ids.data(), num_poses,
                    atoms.data(), atoms.size(),
                    nodes.data(), nodes.size(),
                    intra.data(), intra.size(),
                    poses.data(), pose_stride, grad_stride,
                    max_atoms, max_nodes, v_curl, use_non_cache,
                    out_energies.data(), out_grads.data(), out_coords.data()
                );
            },
            nb::arg("desc_int"),
            nb::arg("gyrations"),
            nb::arg("pose_ligand_ids"),
            nb::arg("rel_coords"),
            nb::arg("atom_meta"),
            nb::arg("node_geom"),
            nb::arg("node_meta"),
            nb::arg("intra_pairs"),
            nb::arg("poses"),
            nb::arg("max_atoms"),
            nb::arg("max_nodes"),
            nb::arg("v_curl"),
            nb::arg("use_non_cache"),
            nb::arg("out_energies"),
            nb::arg("out_grads"),
            nb::arg("out_coords"),
            nb::arg("atom_charges") = nb::none()
        )
        .def(
            "run_docking_chunks",
            [](MetalContext& self,
               I32_2D desc_int,
               F32_1D gyrations,
               I32_1D chain_ligand_ids,
               F32_2D rel_coords,
               I32_2D atom_meta,
               F32_2D node_geom,
               I32_2D node_meta,
               I32_2D intra_pairs,
               std::tuple<float, float, float> box_min,
               std::tuple<float, float, float> box_max,
               uint32_t steps_per_chunk,
               uint32_t num_chunks,
               uint32_t max_bfgs_iters,
               uint32_t seed,
               uint32_t optimizer_mode,
               float temperature,
               float mutation_amplitude,
               uint32_t max_atoms,
               uint32_t max_nodes,
               uint32_t max_torsions,
               uint32_t flags,
               F32_2D inout_poses,
               F32_2D out_energies,
               std::optional<F32_1D> atom_charges) {
                auto descs = pack_descriptors(desc_int, gyrations);
                auto atoms = pack_ligand_atoms(rel_coords, atom_meta, atom_charges);
                auto nodes = pack_torsion_nodes(node_geom, node_meta);
                auto intra = pack_intra_pairs(intra_pairs);

                size_t total_chains = chain_ligand_ids.shape(0);
                if (inout_poses.shape(0) != total_chains) {
                    throw std::invalid_argument("inout_poses row count must match chain_ligand_ids length.");
                }
                if (out_energies.shape(0) != total_chains || out_energies.shape(1) != 2) {
                    throw std::invalid_argument("out_energies must have shape (total_chains, 2).");
                }

                auto [bx0, by0, bz0] = box_min;
                auto [bx1, by1, bz1] = box_max;

                SearchParams sp{};
                sp.box_min_x = bx0;
                sp.box_min_y = by0;
                sp.box_min_z = bz0;
                sp.temperature = temperature;
                sp.box_max_x = bx1;
                sp.box_max_y = by1;
                sp.box_max_z = bz1;
                sp.mutation_amplitude = mutation_amplitude;
                sp.total_chains = static_cast<uint32_t>(total_chains);
                sp.steps_per_chunk = steps_per_chunk;
                sp.chunk_index = 0u;
                sp.max_bfgs_iters = max_bfgs_iters;
                sp.seed = seed;
                sp.optimizer_mode = optimizer_mode;
                sp.pose_stride = static_cast<uint32_t>(inout_poses.shape(1));
                sp.max_atoms = max_atoms;
                sp.max_nodes = max_nodes;
                sp.max_torsions = max_torsions;
                sp.flags = flags;

                self.run_docking_chunks(
                    descs.data(), descs.size(),
                    chain_ligand_ids.data(), chain_ligand_ids.shape(0),
                    atoms.data(), atoms.size(),
                    nodes.data(), nodes.size(),
                    intra.data(), intra.size(),
                    sp, num_chunks,
                    inout_poses.data(), out_energies.data()
                );
            },
            nb::arg("desc_int"),
            nb::arg("gyrations"),
            nb::arg("chain_ligand_ids"),
            nb::arg("rel_coords"),
            nb::arg("atom_meta"),
            nb::arg("node_geom"),
            nb::arg("node_meta"),
            nb::arg("intra_pairs"),
            nb::arg("box_min"),
            nb::arg("box_max"),
            nb::arg("steps_per_chunk"),
            nb::arg("num_chunks"),
            nb::arg("max_bfgs_iters"),
            nb::arg("seed"),
            nb::arg("optimizer_mode"),
            nb::arg("temperature"),
            nb::arg("mutation_amplitude"),
            nb::arg("max_atoms"),
            nb::arg("max_nodes"),
            nb::arg("max_torsions"),
            nb::arg("flags"),
            nb::arg("inout_poses"),
            nb::arg("out_energies"),
            nb::arg("atom_charges") = nb::none()
        );
}

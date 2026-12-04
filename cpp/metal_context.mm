#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_types.h"
#include "metal_context.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace fs = std::filesystem;

namespace vina_metal {

namespace {

std::string sha256_hex(const std::string& data) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), hash);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(hash[i]);
    }
    return oss.str();
}

std::string default_cache_dir() {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return (fs::path(home) / ".cache" / "vina-metal").string();
    }
    return "/tmp/vina-metal-cache";
}

std::string read_file_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::in | std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open shader file: " + p.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void check_cmd_status(id<MTLCommandBuffer> cmd, const char* op_name) {
    if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cmd error];
        std::string msg = err ? [[err localizedDescription] UTF8String] : "Command buffer error";
        throw std::runtime_error(std::string("Metal ") + op_name + " failed: " + msg);
    }
}

}  // namespace

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    // Resident receptor affinity grids, cell list (for exact non_cache), precalc table, & charge buffers
    id<MTLBuffer> grid_buffer = nil;
    size_t grid_float_count = 0;
    GridParams grid_params{};
    id<MTLBuffer> rec_atoms_buffer = nil;
    id<MTLBuffer> rec_charges_buffer = nil;
    id<MTLBuffer> atom_volumes_buffer = nil;
    id<MTLBuffer> cell_offsets_buffer = nil;
    id<MTLBuffer> cell_indices_buffer = nil;
    CellListParams cell_params{};
    id<MTLBuffer> precalc_buffer = nil;
    PrecalcParams precalc_params{};
    ChargeScoringParams charge_params{};
    uint32_t active_charge_variant = 0u;

    std::string combined_msl_source;
    std::vector<std::string> unspecialized_kernels;
    std::vector<std::string> specialized_kernels;
    uint32_t compiled_variants_mask = 0u;

    std::string shader_dir;
    std::string cache_dir;
    bool archive_cache_hit = false;

    Impl(const std::string& sdir, const std::string& cdir)
        : shader_dir(sdir), cache_dir(cdir.empty() ? default_cache_dir() : cdir) {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                throw std::runtime_error("No Metal-capable GPU device found on this macOS system.");
            }
            queue = [device newCommandQueue];
            if (!queue) {
                throw std::runtime_error("Failed to create MTLCommandQueue.");
            }
        }
    }

    id<MTLComputePipelineState> get_pipeline(const std::string& name) const {
        auto it = pipelines.find(name);
        if (it == pipelines.end()) {
            throw std::runtime_error("Metal compute pipeline not compiled/registered: " + name);
        }
        return it->second;
    }

    id<MTLBuffer> make_shared_buffer(const void* data, size_t nbytes) const {
        size_t alloc = std::max<size_t>(16, nbytes);
        id<MTLBuffer> buf = nil;
        if (data != nullptr && nbytes > 0) {
            buf = [device newBufferWithBytes:data length:alloc options:MTLResourceStorageModeShared];
        } else {
            buf = [device newBufferWithLength:alloc options:MTLResourceStorageModeShared];
            if (buf) {
                std::memset([buf contents], 0, alloc);
            }
        }
        if (!buf) {
            throw std::runtime_error("Failed to allocate shared MTLBuffer of " + std::to_string(alloc) + " bytes.");
        }
        return buf;
    }

    id<MTLBuffer> make_private_buffer(size_t nbytes) const {
        size_t alloc = std::max<size_t>(16, nbytes);
        id<MTLBuffer> buf = [device newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
        if (!buf) {
            throw std::runtime_error("Failed to allocate private MTLBuffer of " + std::to_string(alloc) + " bytes.");
        }
        return buf;
    }

    void compile_library(const std::string& msl_source) {
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }

        NSError* err = nil;
        NSString* src_ns = [NSString stringWithUTF8String:msl_source.c_str()];
        id<MTLLibrary> lib = [device newLibraryWithSource:src_ns options:opts error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "Unknown Metal compile error";
            throw std::runtime_error("Metal shader compilation failed: " + msg);
        }
        library = lib;
        combined_msl_source = msl_source;
    }

    bool ensure_charge_variant(uint32_t variant) {
        variant &= 3u;
        if ((compiled_variants_mask & (1u << variant)) != 0u) {
            return true;
        }
        if (!library) {
            throw std::runtime_error("Metal shader library not compiled.");
        }

        @autoreleasepool {
            std::string dev_name = [[device name] UTF8String];
            std::string key_input = dev_name + "\n" + combined_msl_source + "\nV:" + std::to_string(variant);
            if (variant == 0u) {
                for (const auto& k : unspecialized_kernels) {
                    key_input += "\nU:" + k;
                }
            }
            for (const auto& k : specialized_kernels) {
                key_input += "\nS:" + k;
            }
            std::string hash = sha256_hex(key_input);

            std::error_code ec;
            fs::create_directories(cache_dir, ec);
            fs::path archive_path = fs::path(cache_dir) /
                ("pipelines_" + hash.substr(0, 24) + "_c" + std::to_string(variant) + ".metallib_archive");
            NSURL* archive_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];

            id<MTLBinaryArchive> archive = nil;
            bool loaded_from_disk = false;
            if (fs::exists(archive_path)) {
                MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
                desc.url = archive_url;
                NSError* arch_err = nil;
                archive = [device newBinaryArchiveWithDescriptor:desc error:&arch_err];
                if (archive && !arch_err) {
                    loaded_from_disk = true;
                }
            }
            if (!archive) {
                MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
                desc.url = nil;
                NSError* arch_err = nil;
                archive = [device newBinaryArchiveWithDescriptor:desc error:&arch_err];
            }

            bool need_serialize = !loaded_from_disk;

            auto build_pso = [&](id<MTLFunction> fn, const std::string& pso_key) {
                MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                pdesc.computeFunction = fn;
                if (archive) {
                    pdesc.binaryArchives = @[archive];
                }

                NSError* pipe_err = nil;
                id<MTLComputePipelineState> pso =
                    [device newComputePipelineStateWithDescriptor:pdesc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&pipe_err];
                if (!pso) {
                    std::string msg = pipe_err ? [[pipe_err localizedDescription] UTF8String] : "Unknown pipeline error";
                    throw std::runtime_error("Failed to build Metal pipeline '" + pso_key + "': " + msg);
                }
                pipelines[pso_key] = pso;

                if (archive && !loaded_from_disk) {
                    NSError* add_err = nil;
                    [archive addComputePipelineFunctionsWithDescriptor:pdesc error:&add_err];
                }
            };

            if (variant == 0u) {
                for (const auto& kname : unspecialized_kernels) {
                    NSString* fn_name = [NSString stringWithUTF8String:kname.c_str()];
                    id<MTLFunction> fn = [library newFunctionWithName:fn_name];
                    if (!fn) {
                        throw std::runtime_error("Metal kernel function not found in library: " + kname);
                    }
                    build_pso(fn, kname);
                }
            }

            bool has_solv_q = (variant & 1u) != 0u;
            bool has_elec = (variant & 2u) != 0u;
            MTLFunctionConstantValues* fc = [[MTLFunctionConstantValues alloc] init];
            [fc setConstantValue:&has_solv_q type:MTLDataTypeBool atIndex:0];
            [fc setConstantValue:&has_elec type:MTLDataTypeBool atIndex:1];

            const std::string suffix = "_c" + std::to_string(variant);
            for (const auto& kname : specialized_kernels) {
                NSString* fn_name = [NSString stringWithUTF8String:kname.c_str()];
                NSError* fn_err = nil;
                id<MTLFunction> fn = [library newFunctionWithName:fn_name constantValues:fc error:&fn_err];
                if (!fn) {
                    std::string msg = fn_err ? [[fn_err localizedDescription] UTF8String] : "Unknown function error";
                    throw std::runtime_error(
                        "Failed to specialize Metal kernel '" + kname + suffix + "': " + msg
                    );
                }
                build_pso(fn, kname + suffix);
            }

            if (archive && need_serialize) {
                NSError* ser_err = nil;
                [archive serializeToURL:archive_url error:&ser_err];
            }

            compiled_variants_mask |= (1u << variant);
            if (variant == 0u) {
                archive_cache_hit = loaded_from_disk;
            }
            return loaded_from_disk;
        }
    }

    bool compile_default_shaders(const std::string& msl_source,
                                 const std::vector<std::string>& unsized_kernels,
                                 const std::vector<std::string>& spec_kernels) {
        @autoreleasepool {
            compile_library(msl_source);
            pipelines.clear();
            compiled_variants_mask = 0u;
            unspecialized_kernels = unsized_kernels;
            specialized_kernels = spec_kernels;
            return ensure_charge_variant(0u);
        }
    }

    bool compile_and_cache(const std::string& msl_source,
                           const std::vector<std::string>& kernel_names) {
        @autoreleasepool {
            std::string dev_name = [[device name] UTF8String];
            std::string key_input = dev_name + "\n" + msl_source;
            for (const auto& k : kernel_names) {
                key_input += "\nK:" + k;
            }
            std::string hash = sha256_hex(key_input);

            std::error_code ec;
            fs::create_directories(cache_dir, ec);
            fs::path archive_path = fs::path(cache_dir) / ("pipelines_" + hash.substr(0, 24) + ".metallib_archive");
            NSURL* archive_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];

            compile_library(msl_source);
            unspecialized_kernels = kernel_names;
            specialized_kernels.clear();
            compiled_variants_mask = 0u;

            id<MTLBinaryArchive> archive = nil;
            bool loaded_from_disk = false;
            if (fs::exists(archive_path)) {
                MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
                desc.url = archive_url;
                NSError* arch_err = nil;
                archive = [device newBinaryArchiveWithDescriptor:desc error:&arch_err];
                if (archive && !arch_err) {
                    loaded_from_disk = true;
                }
            }
            if (!archive) {
                MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
                desc.url = nil;
                NSError* arch_err = nil;
                archive = [device newBinaryArchiveWithDescriptor:desc error:&arch_err];
            }

            pipelines.clear();
            bool need_serialize = !loaded_from_disk;

            for (const auto& kname : kernel_names) {
                NSString* fn_name = [NSString stringWithUTF8String:kname.c_str()];
                id<MTLFunction> fn = [library newFunctionWithName:fn_name];
                if (!fn) {
                    throw std::runtime_error("Metal kernel function not found in library: " + kname);
                }

                MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                pdesc.computeFunction = fn;
                if (archive) {
                    pdesc.binaryArchives = @[archive];
                }

                NSError* pipe_err = nil;
                id<MTLComputePipelineState> pso =
                    [device newComputePipelineStateWithDescriptor:pdesc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&pipe_err];
                if (!pso) {
                    std::string msg = pipe_err ? [[pipe_err localizedDescription] UTF8String] : "Unknown pipeline error";
                    throw std::runtime_error("Failed to build Metal pipeline '" + kname + "': " + msg);
                }
                pipelines[kname] = pso;

                if (archive && !loaded_from_disk) {
                    NSError* add_err = nil;
                    [archive addComputePipelineFunctionsWithDescriptor:pdesc error:&add_err];
                }
            }

            if (archive && need_serialize) {
                NSError* ser_err = nil;
                [archive serializeToURL:archive_url error:&ser_err];
            }

            archive_cache_hit = loaded_from_disk;
            return loaded_from_disk;
        }
    }
};

MetalContext::MetalContext(const std::string& shader_dir, const std::string& cache_dir)
    : impl_(std::make_unique<Impl>(shader_dir, cache_dir)) {
    if (!shader_dir.empty()) {
        fs::path common_path = fs::path(shader_dir) / "common.metal";
        if (fs::exists(common_path)) {
            std::string combined = read_file_text(common_path);
            std::vector<std::string> unsized_kernels = {"smoke_scale_add"};
            std::vector<std::string> spec_kernels;

            fs::path grid_path = fs::path(shader_dir) / "grid_maps.metal";
            if (fs::exists(grid_path)) {
                combined += "\n// === grid_maps.metal ===\n" + read_file_text(grid_path);
                spec_kernels.push_back("compute_affinity_grids");
            }

            fs::path kin_path = fs::path(shader_dir) / "kinematics.metal";
            if (fs::exists(kin_path)) {
                combined += "\n// === kinematics.metal ===\n" + read_file_text(kin_path);
            }

            fs::path dock_path = fs::path(shader_dir) / "docking.metal";
            if (fs::exists(dock_path)) {
                combined += "\n// === docking.metal ===\n" + read_file_text(dock_path);
                spec_kernels.push_back("score_poses");
                spec_kernels.push_back("dock_mc_chunk");
            }

            impl_->compile_default_shaders(combined, unsized_kernels, spec_kernels);
        }
    }
}

MetalContext::~MetalContext() = default;

DeviceInfo MetalContext::device_info() const {
    @autoreleasepool {
        DeviceInfo info;
        info.name = [[impl_->device name] UTF8String];
        info.recommended_max_working_set_size =
            static_cast<uint64_t>([impl_->device recommendedMaxWorkingSetSize]);
        info.max_buffer_length = static_cast<uint64_t>([impl_->device maxBufferLength]);
        MTLSize mtg = [impl_->device maxThreadsPerThreadgroup];
        info.max_threads_per_threadgroup = static_cast<uint32_t>(mtg.width);
        info.has_unified_memory = static_cast<bool>([impl_->device hasUnifiedMemory]);
        info.archive_cache_hit = impl_->archive_cache_hit;
        return info;
    }
}

bool MetalContext::compile_source(const std::string& msl_source,
                                  const std::vector<std::string>& kernel_names) {
    return impl_->compile_and_cache(msl_source, kernel_names);
}

void MetalContext::smoke_scale_add(float* data, size_t count, float scale, float bias) {
    if (count == 0) {
        return;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipeline("smoke_scale_add");
        const size_t nbytes = count * sizeof(float);
        id<MTLBuffer> buf = impl_->make_shared_buffer(data, nbytes);

        struct SmokeParams {
            float scale;
            float bias;
            uint32_t count;
            uint32_t pad;
        } params{scale, bias, static_cast<uint32_t>(count), 0u};

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];

        NSUInteger tg_width = std::min<NSUInteger>([pso maxTotalThreadsPerThreadgroup], 256);
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg_width, count), 1, 1)];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        check_cmd_status(cmd, "smoke_scale_add");

        std::memcpy(data, [buf contents], nbytes);
    }
}

void MetalContext::build_affinity_grids(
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
    const ChargeScoringParams& charge_params,
    const float* rec_charges,
    size_t num_rec_charges,
    const float* atom_volumes,
    size_t num_atom_volumes
) {
    @autoreleasepool {
        const uint32_t charge_variant = charge_params.flags & 3u;
        const bool has_solv_q = (charge_variant & 1u) != 0u;
        const bool has_elec = (charge_variant & 2u) != 0u;

        if ((has_solv_q || has_elec) && num_receptor_atoms > 0) {
            if (rec_charges == nullptr || num_rec_charges != num_receptor_atoms) {
                throw std::invalid_argument(
                    "rec_charges must be provided with length matching num_receptor_atoms when charge scoring is active."
                );
            }
        }
        if (has_solv_q) {
            if (atom_volumes == nullptr || num_atom_volumes < static_cast<size_t>(precalc_params.num_types)) {
                throw std::invalid_argument(
                    "atom_volumes must be provided with length >= num_types when charge-dependent solvation is active."
                );
            }
        }

        impl_->ensure_charge_variant(charge_variant);
        id<MTLComputePipelineState> pso =
            impl_->get_pipeline("compute_affinity_grids_c" + std::to_string(charge_variant));

        GridParams gp = grid_params;
        const int32_t extra_channels = (has_solv_q ? 1 : 0) + (has_elec ? 1 : 0);
        gp.extra_grid_channels = extra_channels;
        const size_t total_gpu_grid_floats =
            static_cast<size_t>(gp.num_active_types + extra_channels) * static_cast<size_t>(gp.total_grid_points);

        if (out_grids != nullptr && out_grids_floats > total_gpu_grid_floats) {
            throw std::invalid_argument("out_grids_floats exceeds allocated GPU affinity grid buffer size.");
        }

        id<MTLBuffer> buf_active = impl_->make_shared_buffer(active_xs_types, num_active_types * sizeof(int32_t));
        id<MTLBuffer> buf_rec = impl_->make_shared_buffer(receptor_atoms, num_receptor_atoms * sizeof(ReceptorAtom));
        id<MTLBuffer> buf_cell_off = impl_->make_shared_buffer(cell_offsets, num_cell_offsets * sizeof(int32_t));
        id<MTLBuffer> buf_cell_idx = impl_->make_shared_buffer(cell_atom_indices, num_cell_indices * sizeof(int32_t));
        id<MTLBuffer> buf_precalc = impl_->make_shared_buffer(precalc_smooth, precalc_smooth_floats * sizeof(float));
        id<MTLBuffer> buf_grids = impl_->make_shared_buffer(nullptr, total_gpu_grid_floats * sizeof(float));

        id<MTLBuffer> buf_rec_charges =
            ((has_solv_q || has_elec) && rec_charges != nullptr && num_rec_charges > 0)
                ? impl_->make_shared_buffer(rec_charges, num_rec_charges * sizeof(float))
                : impl_->make_shared_buffer(nullptr, 16);
        id<MTLBuffer> buf_atom_volumes =
            (has_solv_q && atom_volumes != nullptr && num_atom_volumes > 0)
                ? impl_->make_shared_buffer(atom_volumes, num_atom_volumes * sizeof(float))
                : impl_->make_shared_buffer(nullptr, 16);

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&gp length:sizeof(GridParams) atIndex:0];
        [enc setBytes:&cell_params length:sizeof(CellListParams) atIndex:1];
        [enc setBytes:&precalc_params length:sizeof(PrecalcParams) atIndex:2];
        [enc setBuffer:buf_active offset:0 atIndex:3];
        [enc setBuffer:buf_rec offset:0 atIndex:4];
        [enc setBuffer:buf_cell_off offset:0 atIndex:5];
        [enc setBuffer:buf_cell_idx offset:0 atIndex:6];
        [enc setBuffer:buf_precalc offset:0 atIndex:7];
        [enc setBuffer:buf_grids offset:0 atIndex:8];
        [enc setBytes:&charge_params length:sizeof(ChargeScoringParams) atIndex:9];
        [enc setBuffer:buf_rec_charges offset:0 atIndex:10];
        [enc setBuffer:buf_atom_volumes offset:0 atIndex:11];

        MTLSize grid_size = MTLSizeMake(gp.dim_x, gp.dim_y, gp.dim_z);
        MTLSize tg_size = MTLSizeMake(
            std::min<NSUInteger>(8, gp.dim_x),
            std::min<NSUInteger>(8, gp.dim_y),
            std::min<NSUInteger>(4, gp.dim_z)
        );
        [enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        check_cmd_status(cmd, "compute_affinity_grids");

        impl_->grid_buffer = buf_grids;
        impl_->grid_float_count = total_gpu_grid_floats;
        impl_->grid_params = gp;
        impl_->rec_atoms_buffer = buf_rec;
        impl_->rec_charges_buffer = buf_rec_charges;
        impl_->atom_volumes_buffer = buf_atom_volumes;
        impl_->cell_offsets_buffer = buf_cell_off;
        impl_->cell_indices_buffer = buf_cell_idx;
        impl_->cell_params = cell_params;
        impl_->precalc_buffer = buf_precalc;
        impl_->precalc_params = precalc_params;
        impl_->charge_params = charge_params;
        impl_->active_charge_variant = charge_variant;

        if (out_grids != nullptr && out_grids_floats > 0) {
            std::memcpy(out_grids, [buf_grids contents], out_grids_floats * sizeof(float));
        }
    }
}

void MetalContext::score_poses(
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
    float* out_energies,
    float* out_grads,
    float* out_coords
) {
    if (num_poses == 0) {
        return;
    }
    if (!impl_->grid_buffer || !impl_->precalc_buffer) {
        throw std::runtime_error("Affinity grids must be built via build_affinity_grids() before score_poses().");
    }

    @autoreleasepool {
        impl_->ensure_charge_variant(impl_->active_charge_variant);
        id<MTLComputePipelineState> pso =
            impl_->get_pipeline("score_poses_c" + std::to_string(impl_->active_charge_variant));

        ScorePosesParams sp{};
        sp.num_poses = static_cast<uint32_t>(num_poses);
        sp.pose_stride = pose_stride;
        sp.grad_stride = grad_stride;
        sp.max_atoms = max_atoms;
        sp.max_nodes = max_nodes;
        sp.v_curl = v_curl;
        sp.use_non_cache = use_non_cache ? 1u : 0u;

        id<MTLBuffer> buf_descs = impl_->make_shared_buffer(descs, num_ligands * sizeof(LigandDescriptor));
        id<MTLBuffer> buf_lids = impl_->make_shared_buffer(pose_ligand_ids, num_poses * sizeof(int32_t));
        id<MTLBuffer> buf_atoms = impl_->make_shared_buffer(atoms, num_atoms * sizeof(LigandAtom));
        id<MTLBuffer> buf_nodes = impl_->make_shared_buffer(nodes, num_nodes * sizeof(TorsionNode));
        id<MTLBuffer> buf_intra = impl_->make_shared_buffer(intra_pairs, num_intra * sizeof(IntraPair));
        id<MTLBuffer> buf_poses = impl_->make_shared_buffer(poses, num_poses * pose_stride * sizeof(float));

        id<MTLBuffer> buf_energies = impl_->make_shared_buffer(nullptr, num_poses * 2 * sizeof(float));
        id<MTLBuffer> buf_grads = impl_->make_shared_buffer(nullptr, num_poses * grad_stride * sizeof(float));
        id<MTLBuffer> buf_coords = impl_->make_shared_buffer(nullptr, num_poses * max_atoms * 3 * sizeof(float));

        size_t v3_bytes = num_poses * (2 * size_t(max_atoms) + 4 * size_t(max_nodes)) * 16;
        size_t q4_bytes = num_poses * size_t(max_nodes) * 16;
        size_t pg_bytes = num_poses * (size_t(pose_stride) + size_t(grad_stride)) * sizeof(float);
        id<MTLBuffer> buf_v3 = impl_->make_private_buffer(v3_bytes);
        id<MTLBuffer> buf_q4 = impl_->make_private_buffer(q4_bytes);
        id<MTLBuffer> buf_pg = impl_->make_private_buffer(pg_bytes);

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&impl_->grid_params length:sizeof(GridParams) atIndex:0];
        [enc setBytes:&impl_->cell_params length:sizeof(CellListParams) atIndex:1];
        [enc setBytes:&impl_->precalc_params length:sizeof(PrecalcParams) atIndex:2];
        [enc setBytes:&sp length:sizeof(ScorePosesParams) atIndex:3];
        [enc setBuffer:impl_->grid_buffer offset:0 atIndex:4];
        [enc setBuffer:impl_->rec_atoms_buffer offset:0 atIndex:5];
        [enc setBuffer:impl_->cell_offsets_buffer offset:0 atIndex:6];
        [enc setBuffer:impl_->cell_indices_buffer offset:0 atIndex:7];
        [enc setBuffer:impl_->precalc_buffer offset:0 atIndex:8];
        [enc setBuffer:buf_descs offset:0 atIndex:9];
        [enc setBuffer:buf_lids offset:0 atIndex:10];
        [enc setBuffer:buf_atoms offset:0 atIndex:11];
        [enc setBuffer:buf_nodes offset:0 atIndex:12];
        [enc setBuffer:buf_intra offset:0 atIndex:13];
        [enc setBuffer:buf_poses offset:0 atIndex:14];
        [enc setBuffer:buf_energies offset:0 atIndex:15];
        [enc setBuffer:buf_grads offset:0 atIndex:16];
        [enc setBuffer:buf_coords offset:0 atIndex:17];
        [enc setBuffer:buf_v3 offset:0 atIndex:18];
        [enc setBuffer:buf_q4 offset:0 atIndex:19];
        [enc setBuffer:buf_pg offset:0 atIndex:20];
        [enc setBytes:&impl_->charge_params length:sizeof(ChargeScoringParams) atIndex:21];
        [enc setBuffer:impl_->rec_charges_buffer offset:0 atIndex:22];
        [enc setBuffer:impl_->atom_volumes_buffer offset:0 atIndex:23];

        NSUInteger tg_width = std::min<NSUInteger>([pso maxTotalThreadsPerThreadgroup], 128);
        [enc dispatchThreads:MTLSizeMake(num_poses, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg_width, num_poses), 1, 1)];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        check_cmd_status(cmd, "score_poses");

        if (out_energies) {
            std::memcpy(out_energies, [buf_energies contents], num_poses * 2 * sizeof(float));
        }
        if (out_grads) {
            std::memcpy(out_grads, [buf_grads contents], num_poses * grad_stride * sizeof(float));
        }
        if (out_coords) {
            std::memcpy(out_coords, [buf_coords contents], num_poses * max_atoms * 3 * sizeof(float));
        }
    }
}

void MetalContext::run_docking_chunks(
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
    float* inout_poses,
    float* out_energies
) {
    if (total_chains == 0 || num_chunks == 0) {
        return;
    }
    if (!impl_->grid_buffer || !impl_->precalc_buffer) {
        throw std::runtime_error("Affinity grids must be built via build_affinity_grids() before docking.");
    }

    @autoreleasepool {
        impl_->ensure_charge_variant(impl_->active_charge_variant);
        id<MTLComputePipelineState> pso =
            impl_->get_pipeline("dock_mc_chunk_c" + std::to_string(impl_->active_charge_variant));

        const uint32_t max_dof = 6u + base_params.max_torsions;
        const uint32_t pose_stride = base_params.pose_stride;
        // Coalesced SoA workspace per chain: cur_pose + cand_pose + pose_orig + pose_trial +
        // 6*max_dof + mat_area
        const uint32_t tri_h = (max_dof <= 22u) ? ((max_dof * (max_dof + 1u)) / 2u) : 0u;
        const uint32_t lbfgs_area = 12u * max_dof + 12u;
        const uint32_t mat_area = std::max(tri_h, lbfgs_area);
        const uint32_t bfgs_stride = 4u * pose_stride + 6u * max_dof + mat_area;

        base_params.total_chains = static_cast<uint32_t>(total_chains);
        base_params.bfgs_stride = bfgs_stride;

        id<MTLBuffer> buf_descs = impl_->make_shared_buffer(descs, num_ligands * sizeof(LigandDescriptor));
        id<MTLBuffer> buf_lids = impl_->make_shared_buffer(chain_ligand_ids, total_chains * sizeof(int32_t));
        id<MTLBuffer> buf_atoms = impl_->make_shared_buffer(atoms, num_atoms * sizeof(LigandAtom));
        id<MTLBuffer> buf_nodes = impl_->make_shared_buffer(nodes, num_nodes * sizeof(TorsionNode));
        id<MTLBuffer> buf_intra = impl_->make_shared_buffer(intra_pairs, num_intra * sizeof(IntraPair));

        size_t pose_bytes = total_chains * pose_stride * sizeof(float);
        size_t energy_bytes = total_chains * 2 * sizeof(float);
        id<MTLBuffer> buf_cur_poses = impl_->make_shared_buffer(inout_poses, pose_bytes);
        id<MTLBuffer> buf_cur_energies = impl_->make_shared_buffer(nullptr, energy_bytes);
        id<MTLBuffer> buf_best_poses = impl_->make_shared_buffer(nullptr, pose_bytes);
        id<MTLBuffer> buf_best_energies = impl_->make_shared_buffer(nullptr, energy_bytes);

        id<MTLBuffer> buf_rngs = impl_->make_private_buffer(total_chains * 16);
        size_t v3_bytes = total_chains * (2 * size_t(base_params.max_atoms) + 4 * size_t(base_params.max_nodes)) * 16;
        size_t q4_bytes = total_chains * size_t(base_params.max_nodes) * 16;
        size_t bfgs_bytes = total_chains * size_t(bfgs_stride) * sizeof(float);
        id<MTLBuffer> buf_v3 = impl_->make_private_buffer(v3_bytes);
        id<MTLBuffer> buf_q4 = impl_->make_private_buffer(q4_bytes);
        id<MTLBuffer> buf_bfgs = impl_->make_private_buffer(bfgs_bytes);

        NSUInteger tg_width = std::min<NSUInteger>([pso maxTotalThreadsPerThreadgroup], 128);
        MTLSize grid_size = MTLSizeMake(total_chains, 1, 1);
        MTLSize tg_size = MTLSizeMake(std::min<NSUInteger>(tg_width, total_chains), 1, 1);

        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            SearchParams sp = base_params;
            sp.chunk_index = chunk;

            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBytes:&impl_->grid_params length:sizeof(GridParams) atIndex:0];
            [enc setBytes:&impl_->cell_params length:sizeof(CellListParams) atIndex:1];
            [enc setBytes:&impl_->precalc_params length:sizeof(PrecalcParams) atIndex:2];
            [enc setBytes:&sp length:sizeof(SearchParams) atIndex:3];
            [enc setBuffer:impl_->grid_buffer offset:0 atIndex:4];
            [enc setBuffer:impl_->rec_atoms_buffer offset:0 atIndex:5];
            [enc setBuffer:impl_->cell_offsets_buffer offset:0 atIndex:6];
            [enc setBuffer:impl_->cell_indices_buffer offset:0 atIndex:7];
            [enc setBuffer:impl_->precalc_buffer offset:0 atIndex:8];
            [enc setBuffer:buf_descs offset:0 atIndex:9];
            [enc setBuffer:buf_lids offset:0 atIndex:10];
            [enc setBuffer:buf_atoms offset:0 atIndex:11];
            [enc setBuffer:buf_nodes offset:0 atIndex:12];
            [enc setBuffer:buf_intra offset:0 atIndex:13];
            [enc setBuffer:buf_cur_poses offset:0 atIndex:14];
            [enc setBuffer:buf_cur_energies offset:0 atIndex:15];
            [enc setBuffer:buf_best_poses offset:0 atIndex:16];
            [enc setBuffer:buf_best_energies offset:0 atIndex:17];
            [enc setBuffer:buf_rngs offset:0 atIndex:18];
            [enc setBuffer:buf_v3 offset:0 atIndex:19];
            [enc setBuffer:buf_q4 offset:0 atIndex:20];
            [enc setBuffer:buf_bfgs offset:0 atIndex:21];
            [enc setBytes:&impl_->charge_params length:sizeof(ChargeScoringParams) atIndex:22];
            [enc setBuffer:impl_->rec_charges_buffer offset:0 atIndex:23];
            [enc setBuffer:impl_->atom_volumes_buffer offset:0 atIndex:24];

            [enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];
            check_cmd_status(cmd, "dock_mc_chunk");
        }

        if (inout_poses) {
            std::memcpy(inout_poses, [buf_best_poses contents], pose_bytes);
        }
        if (out_energies) {
            std::memcpy(out_energies, [buf_best_energies contents], energy_bytes);
        }
    }
}

bool MetalContext::has_affinity_grids() const {
    return impl_->grid_buffer != nil;
}

size_t MetalContext::affinity_grid_floats() const {
    return impl_->grid_float_count;
}

uint32_t MetalContext::active_charge_variant() const {
    return impl_->active_charge_variant;
}

}  // namespace vina_metal

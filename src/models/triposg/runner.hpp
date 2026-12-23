// TripoSG: HIP-free interface of the image -> GLB generator for the server
// (gufo serve objekt). CreateObjektRunner lives in the HIP library; the CPU-only
// build links a stub that reports the missing GPU path.
// AI-assisted (Claude Code), 2026-11-12.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/core/mesh/print_ready.hpp"

namespace gufo::triposg {

// A further view of the same object (TRELLIS.2 multi-image conditioning).
struct ObjektView {
    std::vector<std::uint8_t> rgba;  // packed RGBA8
    int width = 0, height = 0;
};

struct ObjektRequest {
    std::vector<std::uint8_t> rgba;  // packed RGBA8 (the first / only view)
    int width = 0, height = 0;
    std::vector<ObjektView> more_views;   // views 2..n (`images`), empty for one image
    std::string multi_mode = "stochastic";   // several views: stochastic | multidiffusion
    // Hunyuan3D-2mv: view index of `rgba` and of each `more_views` entry (front 0, left 1, back 2,
    // right 3); empty = front, left, back, right in that order.
    std::vector<int> view_ids;
    int steps = 50;
    float guidance = 7.f;
    std::uint64_t seed = 42;
    int resolution = 512;
    int max_faces = 200000;
    bool preview = true;
    // TripoSG, experimental (0 = the model's default): DINOv2 input size (a multiple of 14 from 224
    // to 518) and latent tokens 2048 / 4096.
    int image_size = 0;
    int num_tokens = 0;
    bool texture = false;   // TRELLIS.2: texture flow + decoder (vertex colours)
    int texture_size = 1024;   // TRELLIS.2 with texture: 0 = vertex colours, else baked PBR textures of this size
    // TRELLIS.2 with texture: factor on the predicted metallic (1 = the model's value as the original;
    // the 1024 texture flow often predicts metal on cloth, microsoft/TRELLIS.2#207).
    double metallic_scale = 1.0;
    // Print-ready result ("druckfertig", src/core/mesh/print_ready.hpp): the runner hands the final
    // mesh back in ObjektResult::print_source, the service closes, smooths and scales it.
    bool print_ready = false;
    double print_height_mm = 0;        // total height (wins when > 0)
    double print_eye_height_mm = 0;    // sole to eyes, eyes at print_eye_ratio of the height
    double print_eye_ratio = 0.93;
    std::string print_format = "both";   // stl | glb | both
    // Hi3D / Direct3D-V3 (mesh refiners): the coarse mesh as GLB bytes (`mesh` or the result of `source_job`).
    std::vector<std::uint8_t> mesh_glb;
    // Direct3D-V3: most sparse tokens per stage (0 = the model's default, 180 000).
    int max_tokens = 0;
    // UniRig (rigging): skeleton class token, "articulationxl" (default) or "vroid".
    std::string rig_class;
    // UniRig: skull region follows the head joint 100 %: 1 on, 0 off, -1 by skeleton class
    // (default: on for vroid, off for articulationxl; unirig::default_rigid_head).
    int rig_rigid_head = -1;
    // UniRig: region of the rigid head, "height" or "connected"; "" = environment GUFO_UNIRIG_RIGID_HEAD_MODE,
    // else the default of the class (unirig::default_rigid_head_mode).
    std::string rig_rigid_head_mode;
    // UniRig: move an implausibly high head joint down (unirig::fix_head_joint): 1 on, 0 off, -1 = environment
    // GUFO_UNIRIG_FIX_HEAD_JOINT, else the default of the class (unirig::default_fix_head_joint: on for vroid).
    int rig_fix_head_joint = -1;
    // UniRig: weights of free bones in the wrong place go to the other bones (unirig::check_stray_bones): 1 on, 0 off,
    // -1 = environment GUFO_UNIRIG_FIX_STRAY_BONES, else the default of the class (unirig::default_fix_stray_bones: on for vroid).
    int rig_fix_stray_bones = -1;
    // UniRig: an implausible skeleton is generated again with the next seeds, at most this many times; -1 = environment
    // GUFO_UNIRIG_RETRY_IMPLAUSIBLE, else the default of the class (unirig::default_retry_implausible: 3 for vroid).
    int rig_retry_implausible = -1;
    // UniRig: grammar of a complete humanoid (22 body + 30 hand joints); only with a class that has a parts table.
    bool rig_full_hands = false;
    // Hunyuan3D Paint (texture an existing mesh): views of the multiview diffusion (6..9), view size
    // (512 / 768), RealESRGAN on the views, metallic / roughness, all references into the reference
    // attention (the original uses only the first).
    int paint_views = 6;
    int paint_view_size = 512;
    bool paint_super_resolution = true;
    bool paint_pbr = true;
    bool paint_all_references = true;
};

struct ObjektResult {
    std::vector<std::uint8_t> glb, preview_png;
    std::size_t vertices = 0, faces = 0, faces_before_decimation = 0;
    float bbox_min[3] = {0, 0, 0}, bbox_max[3] = {0, 0, 0};
    double volume = 0;
    bool closed = false;
    double seconds_encode = 0, seconds_denoise = 0, seconds_decode = 0, seconds_mesh = 0;
    int resolution = 0;       // grid actually used (TRELLIS.2 1536 may step down under the token cap; 0 = as requested)
    std::size_t tokens = 0;   // TRELLIS.2: tokens of the last shape flow
    // Model specific telemetry: a JSON object (UniRig: bones, names, timings), "" = none.
    std::string extra_json;
    // With request.print_ready: the exported mesh (glTF frame, Y up) with vertex colours when the
    // model has them; the service consumes and clears it.
    gufo::mesh::PrintMesh print_source;
};

using ObjektProgress = std::function<void(const std::string& phase, int completed, int total)>;

class ObjektRunner {
public:
    virtual ~ObjektRunner() = default;
    virtual bool Run(const ObjektRequest& request, const ObjektProgress& progress, const std::atomic<bool>* cancel,
                     ObjektResult* result, std::string* error) = 0;
    virtual std::size_t weight_bytes() const = 0;
    // Sampler default when the request omits `steps` (TripoSG 50, TRELLIS.2 12).
    virtual int default_steps() const { return 50; }
    // CFG scale when the request omits `guidance` (TripoSG 7, Hunyuan3D-2.1 5).
    virtual float default_guidance() const { return 7.f; }
    virtual std::string capability_note() const { return "shape"; }
    // Public model id when one provider serves several (Hunyuan3D-2mv normal / turbo), "" = the provider's.
    virtual std::string model_id() const { return ""; }
    // Attribution the model's licences ask for, shown in /v1/models ("" = none).
    virtual std::string attribution() const { return ""; }
    // Accepted `resolution` values (TripoSG: 256 / 512; TRELLIS.2 adds 1024 / 1536 when the
    // 1024 flows are installed) and the most views one request may carry (`images`).
    virtual std::vector<int> resolutions() const { return {256, 512}; }
    virtual int max_views() const { return 1; }
    // `resolution` when the request omits it.
    virtual int default_resolution() const { return 512; }
    // Hi3D: the request must carry a coarse mesh (`mesh` GLB or `source_job`).
    virtual bool needs_mesh() const { return false; }
    // true: every progress call carries the share of the whole job (done / total), the phase
    // name is only a label (Hi3D: passes of very different length). false: the service maps
    // each phase name to a fixed range (objekt_service.cpp ProgressPercent).
    virtual bool whole_job_progress() const { return false; }
};

// Loads the converted triposg.safetensors onto the GPU (HIP build) or fails with *error.
std::unique_ptr<ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error);

}  // namespace gufo::triposg

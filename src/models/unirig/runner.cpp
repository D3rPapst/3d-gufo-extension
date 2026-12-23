// UniRig: ObjektRunner on the HIP path (see runner.hpp, pipeline.hpp). Both networks (~2.9 GB F32)
// stay loaded while the runner lives; one job at a time.
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/runner.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/unirig/pipeline.hpp"

namespace gufo::unirig {
namespace {

namespace fs = std::filesystem;

std::string json_string(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        o += c;
    }
    return o + "\"";
}

class UnirigRunner final : public triposg::ObjektRunner {
public:
    UnirigRunner(std::unique_ptr<SkeletonNet> a, std::unique_ptr<SkinNet> b) : skel_(std::move(a)), skin_(std::move(b)) {}

    bool Run(const triposg::ObjektRequest& r, const triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
             triposg::ObjektResult* out, std::string* error) override {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (r.mesh_glb.empty()) {
            if (error) *error = "UniRig needs a mesh (gufo.mesh / mesh, a GLB)";
            return false;
        }
        RigOptions o;
        o.seed = r.seed;
        if (!r.rig_class.empty()) o.cls = r.rig_class;
        o.rigid_head = r.rig_rigid_head < 0 ? default_rigid_head(o.cls) : r.rig_rigid_head != 0;
        o.full_hands = r.rig_full_hands;
        // region of the rigid head: request, else the environment, else the default of the class
        std::string mode_note;
        o.rigid_head_mode = default_rigid_head_mode(o.cls);
        if (!r.rig_rigid_head_mode.empty()) {
            o.rigid_head_mode = r.rig_rigid_head_mode;
        } else if (const char* env = std::getenv("GUFO_UNIRIG_RIGID_HEAD_MODE"); env != nullptr && *env != 0) {
            if (rigid_head_mode_valid(env)) o.rigid_head_mode = env;
            else mode_note = "GUFO_UNIRIG_RIGID_HEAD_MODE is neither \"height\" nor \"connected\", using \"" + o.rigid_head_mode + "\"";
        }
        // switches: request, else the environment ("1" / "true" on, "0" / "false" off), else the default
        auto flag = [](int request, const char* name, bool fallback) {
            if (request >= 0) return request != 0;
            const char* env = std::getenv(name);
            const std::string v = env ? env : "";
            if (v == "1" || v == "true") return true;
            if (v == "0" || v == "false") return false;
            return fallback;
        };
        o.fix_head_joint = flag(r.rig_fix_head_joint, "GUFO_UNIRIG_FIX_HEAD_JOINT", default_fix_head_joint(o.cls));
        o.fix_stray_bones = flag(r.rig_fix_stray_bones, "GUFO_UNIRIG_FIX_STRAY_BONES", default_fix_stray_bones(o.cls));
        o.retry_implausible = default_retry_implausible(o.cls);
        if (r.rig_retry_implausible >= 0) {
            o.retry_implausible = r.rig_retry_implausible;
        } else if (const char* env = std::getenv("GUFO_UNIRIG_RETRY_IMPLAUSIBLE"); env != nullptr && *env >= '0' && *env <= '9') {
            o.retry_implausible = std::atoi(env);
        }
        o.retry_implausible = std::clamp(o.retry_implausible, 0, kMaxRetryImplausible);
        o.cancel = cancel;
        o.progress = [&progress](const std::string& phase, int done, int total) {
            if (progress) progress(phase, done, total);
        };
        RigResult g;
        const bool ok = rig_glb(*skel_, *skin_, r.mesh_glb, o, &g, error);
        hi3d::gpu::trim_cache();
        if (!ok) return false;
        // Pipeline notes (rigid head, skipped primitives) go to the worker log and the telemetry.
        if (!mode_note.empty() && o.rigid_head) g.warnings.push_back(mode_note);
        std::string warnings;
        for (const std::string& w : g.warnings) {
            std::fprintf(stderr, "unirig: %s\n", w.c_str());
            warnings += (warnings.empty() ? "" : ",") + json_string(w);
        }
        std::fflush(stderr);
        out->glb = std::move(g.glb);
        out->vertices = g.vertices;
        out->faces = g.faces;
        out->tokens = g.tokens.size();
        out->seconds_encode = g.seconds_prepare + g.seconds_encode;
        out->seconds_denoise = g.seconds_tokens;
        out->seconds_decode = g.seconds_voxel + g.seconds_skin;
        out->seconds_mesh = g.seconds_reskin + g.seconds_export;
        std::string names;
        for (std::size_t i = 0; i < g.skeleton.names.size(); ++i) names += (i ? "," : "") + json_string(g.skeleton.names[i]);
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "{\"bones\":%zu,\"class\":%s,\"welded_vertices\":%zu,\"voxels\":%zu,\"seconds\":{\"prepare\":%.2f,"
                      "\"encode\":%.2f,\"tokens\":%.2f,\"voxel_skin\":%.2f,\"skin\":%.2f,\"reskin\":%.2f,\"export\":%.2f}",
                      g.skeleton.joints.size(), json_string(g.skeleton.cls).c_str(), g.welded_vertices, g.voxels,
                      g.seconds_prepare, g.seconds_encode, g.seconds_tokens, g.seconds_voxel, g.seconds_skin,
                      g.seconds_reskin, g.seconds_export);
        // rigid head: the mode used ("none" = off or no head joint) and what the region looks like
        std::string head = ",\"rigid_head_mode\":" + json_string(o.rigid_head ? g.rigid_head.used : "none");
        if (o.rigid_head) {
            char hb[256];
            std::snprintf(hb, sizeof hb,
                          ",\"rigid_head_region\":{\"requested\":%s,\"head_joint\":%d,\"head_vertices\":%zu,"
                          "\"transition_vertices\":%zu,\"cut_length\":%.4f,\"face_cut\":%.3f}",
                          json_string(g.rigid_head.requested).c_str(), g.rigid_head.head, g.rigid_head.stats.head_vertices,
                          g.rigid_head.stats.transition_vertices, g.rigid_head.stats.cut_length, g.rigid_head.stats.face_cut);
            head += hb;
        }
        // head joint check: position between neck joint and crown, plausible, moved
        if (g.head_joint.head >= 0) {
            char jb[160];
            std::snprintf(jb, sizeof jb, ",\"head_joint\":{\"index\":%d,\"position\":%.3f,\"plausible\":%s,\"fixed\":%s}", g.head_joint.head,
                          g.head_joint.position, g.head_joint.plausible ? "true" : "false", g.head_joint.fixed ? "true" : "false");
            head += jb;
        }
        // free bones in the wrong place
        head += ",\"stray_bones\":[";
        for (std::size_t i = 0; i < g.stray_bones.size(); ++i) {
            const StrayBone& s = g.stray_bones[i];
            char sb[160];
            std::snprintf(sb, sizeof sb, ",\"vertices\":%zu,\"distance\":%.3f,\"nearest_distance\":%.3f,\"fixed\":%s}", s.vertices, s.distance,
                          s.nearest_distance, s.fixed ? "true" : "false");
            head += std::string(i ? "," : "") + "{\"bone\":" + json_string(g.skeleton.names[s.bone]) + ",\"anchor\":" +
                    json_string(g.skeleton.names[s.anchor]) + ",\"nearest\":" + json_string(g.skeleton.names[s.nearest]) + sb;
        }
        head += "]";
        // skeleton check and the retry: seed that was used, attempts, reasons
        {
            auto list = [](const std::vector<std::string>& v) {
                std::string s = "[";
                for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + json_string(v[i]);
                return s + "]";
            };
            const SkeletonSearch& q = g.skeleton_search;
            head += ",\"seed_used\":" + std::to_string(q.seed_used) + ",\"attempts\":" + std::to_string(q.attempts);
            if (q.check.checked)
                head += std::string(",\"skeleton_check\":{\"plausible\":") + (q.check.plausible ? "true" : "false") + ",\"reasons\":" + list(q.check.reasons) + "}";
            head += ",\"rejected\":[";
            for (std::size_t i = 0; i < q.rejected.size(); ++i)
                head += std::string(i ? "," : "") + "{\"seed\":" + std::to_string(q.rejected[i].seed) + ",\"reasons\":" + list(q.rejected[i].reasons) + "}";
            head += "]";
        }
        out->extra_json = std::string(buf) + "," + telemetry_json(g.skeleton) + ",\"rigid_head\":" +
                          (o.rigid_head ? "true" : "false") + head + ",\"full_hands\":" + (o.full_hands ? "true" : "false") +
                          ",\"warnings\":[" + warnings + "],\"names\":[" + names + "]}";
        return true;
    }
    std::size_t weight_bytes() const override { return skel_->device_bytes() + skin_->device_bytes(); }
    int default_steps() const override { return 1; }
    float default_guidance() const override { return 0.f; }
    std::string capability_note() const override { return "rig"; }
    std::string attribution() const override { return "UniRig (VAST-AI-Research)."; }
    std::vector<int> resolutions() const override { return {0}; }
    int default_resolution() const override { return 0; }
    bool needs_mesh() const override { return true; }
    bool whole_job_progress() const override { return true; }

private:
    std::unique_ptr<SkeletonNet> skel_;
    std::unique_ptr<SkinNet> skin_;
    std::mutex mutex_;
};

}  // namespace

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const fs::path& dir, std::string* error) {
    if (!has_weights(dir)) {
        if (error) *error = "not a converted UniRig directory (unirig_skeleton / unirig_skin.safetensors): " + dir.string();
        return nullptr;
    }
    auto a = CreateSkeletonNet(dir / "unirig_skeleton.safetensors", error);
    if (!a) return nullptr;
    auto b = CreateSkinNet(dir / "unirig_skin.safetensors", error);
    if (!b) return nullptr;
    return std::make_unique<UnirigRunner>(std::move(a), std::move(b));
}

}  // namespace gufo::unirig

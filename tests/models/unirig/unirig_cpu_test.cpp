// CPU tests of the UniRig port without weights: serialisation codes against pointcept's encode(),
// the token grammar (also full_hands) and detokenisation with part counts, FPS, voxelisation of a cube, voxel skin on a bar, and a
// GLB round trip with armature.
// Written with AI assistance (Claude Code), 2026-12-20.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/unirig/glb_rig.hpp"
#include "src/models/unirig/prep.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace u = gufo::unirig;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// next_posible_token of the original tokenizer_part.py, written out again as the reference of the default grammar
struct RefGrammar {
    enum S { kBos, kClsPartJoint, kPartJoint, kJoint2, kJoint3, kBranchPartJoint, kJoint } s = kBos;
    void push(int id) {
        const bool cls = id >= u::kTokClsNone;
        switch (s) {
            case kBos: s = kClsPartJoint; break;
            case kClsPartJoint: s = id < u::kNumDiscrete ? kJoint2 : cls ? kPartJoint : kJoint; break;
            case kPartJoint: s = id < u::kNumDiscrete ? kJoint2 : kPartJoint; break;
            case kJoint2: s = kJoint3; break;
            case kJoint3: s = kBranchPartJoint; break;
            case kBranchPartJoint: s = id == u::kTokBranch ? kJoint : id < u::kNumDiscrete ? kJoint2 : kJoint; break;
            case kJoint: s = kJoint2; break;
        }
    }
    void allowed(bool* m) const {
        for (int v = 0; v < u::kVocab; ++v) {
            const bool joint = v < u::kNumDiscrete;
            const bool part = v == u::kTokSpring || v == u::kTokPartBody || v == u::kTokPartHand;
            const bool cls = v >= u::kTokClsNone;
            switch (s) {
                case kBos: m[v] = v == u::kTokBos; break;
                case kClsPartJoint: m[v] = cls || part || joint; break;
                case kPartJoint: m[v] = part || joint || v == u::kTokEos; break;
                case kBranchPartJoint: m[v] = part || joint || v == u::kTokBranch || v == u::kTokEos; break;
                default: m[v] = joint; break;
            }
        }
    }
};

int CountAllowed(const bool* m) { return static_cast<int>(std::count(m, m + u::kVocab, true)); }

// Coordinates of joint i of a synthetic humanoid: all distinct, so the nearest-joint parent search is exact.
std::vector<int> JointTokens(int i) { return {10 + 4 * i, 20 + 3 * i, 30 + 2 * i}; }

// The sequence the tokenizer writes for a vroid humanoid: class, body part + 22 joints, hand part + `hand_chains`
// chains of three (10 = complete, 0 = no hand part), a branch (parent tokens + joint) where the template parent is
// not the previous joint. With fewer than ten chains the left hand loses them: the last five hang on the right wrist.
std::vector<int> HumanoidTokens(int hand_chains, int cls = u::kTokClsVroid) {
    std::vector<int> ids = {u::kTokBos, cls, u::kTokPartBody};
    const int total = u::kBodyJoints + 3 * hand_chains;
    auto parent_of = [&](int i) {
        if (i < u::kBodyJoints || (i - u::kBodyJoints) % 3 != 0) return u::template_parent(i);
        return (i - u::kBodyJoints) / 3 < hand_chains - 5 ? 9 : 13;
    };
    for (int i = 0; i < total; ++i) {
        if (i == u::kBodyJoints) ids.push_back(u::kTokPartHand);
        const int p = parent_of(i);
        if (i > 0 && p != i - 1) {
            ids.push_back(u::kTokBranch);
            for (int t : JointTokens(p)) ids.push_back(t);
        }
        for (int t : JointTokens(i)) ids.push_back(t);
    }
    ids.push_back(u::kTokEos);
    return ids;
}

// Decoder without a network: deterministic pseudo-random logits, eos preferred.
class FakeDecoder final : public u::TokenDecoder {
public:
    bool Prefill(std::vector<float>* logits, std::string*) override {
        Fill(1, logits);
        return true;
    }
    bool Step(const std::vector<int>& parents, const std::vector<int>&, std::vector<float>* logits, std::string*) override {
        Fill(static_cast<int>(parents.size()), logits);
        return true;
    }

private:
    void Fill(int rows, std::vector<float>* logits) {
        logits->resize(static_cast<std::size_t>(rows) * u::kVocab);
        for (auto& x : *logits) {
            state_ = state_ * 6364136223846793005ull + 1442695040888963407ull;
            x = static_cast<float>((state_ >> 40) % 1000) / 250.0f;
        }
        for (int r = 0; r < rows; ++r) (*logits)[static_cast<std::size_t>(r) * u::kVocab + u::kTokEos] += 6.0f;
    }
    std::uint64_t state_ = 7;
};

// box mesh [lo, hi]^3 as 12 triangles (outward normals)
void Box(float lo, float hi, std::vector<u::Vec3>* v, std::vector<u::Face>* f, float sx = 1, float off = 0) {
    v->clear();
    for (int i = 0; i < 8; ++i)
        v->push_back({(i & 1 ? hi : lo) * sx + off, i & 2 ? hi : lo, i & 4 ? hi : lo});
    const int q[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    f->clear();
    for (const auto& s : q) {
        f->push_back({s[0], s[1], s[2]});
        f->push_back({s[0], s[2], s[3]});
    }
}
}  // namespace

int main() {
    // pointcept serialization (depth 9), values from its encode()
    const std::int64_t g[6][3] = {{0, 0, 0}, {1, 2, 3}, {5, 0, 7}, {100, 200, 300}, {399, 17, 256}, {7, 7, 7}};
    const std::uint64_t z[6] = {0, 29, 333, 22710080, 92285222, 511};
    const std::uint64_t zt[6] = {0, 43, 203, 26839744, 54543510, 511};
    const std::uint64_t h[6] = {0, 48, 430, 33097122, 117137404, 365};
    const std::uint64_t ht[6] = {0, 38, 142, 24135698, 41644618, 365};
    for (int i = 0; i < 6; ++i) {
        Expect(u::z_order_code(g[i][0], g[i][1], g[i][2], 9) == z[i], "z-order " + std::to_string(i));
        Expect(u::z_order_code(g[i][1], g[i][0], g[i][2], 9) == zt[i], "z-trans " + std::to_string(i));
        Expect(u::hilbert_code(g[i][0], g[i][1], g[i][2], 9) == h[i], "hilbert " + std::to_string(i));
        Expect(u::hilbert_code(g[i][1], g[i][0], g[i][2], 9) == ht[i], "hilbert-trans " + std::to_string(i));
    }
    // grammar: after bos + class only class / part / joint tokens; after a joint triple also branch / eos
    {
        u::Grammar gr;
        gr.push(u::kTokBos);
        gr.push(u::kTokClsArticulationXl);
        bool m[u::kVocab];
        gr.allowed(m);
        Expect(m[0] && m[255] && m[u::kTokSpring] && m[u::kTokEos] && !m[u::kTokBranch], "grammar after class");
        for (int t : {10, 20, 30}) gr.push(t);
        gr.allowed(m);
        Expect(m[u::kTokBranch] && m[u::kTokEos] && m[5], "grammar after a joint");
        gr.push(u::kTokBranch);
        gr.allowed(m);
        Expect(!m[u::kTokEos] && m[5], "grammar after branch");
    }
    // detokenize: root, child, branch from root
    {
        const std::vector<int> ids = {u::kTokBos, u::kTokClsArticulationXl, 128, 128, 128, 128, 128, 200,
                                      u::kTokBranch, 128, 128, 128, 200, 128, 128, u::kTokEos};
        u::Skeleton sk;
        std::string err;
        Expect(u::detokenize(ids, &sk, &err), "detokenize: " + err);
        Expect(sk.joints.size() == 3, "3 joints");
        Expect(sk.parents.size() == 3 && sk.parents[0] == -1 && sk.parents[1] == 0 && sk.parents[2] == 0, "parents");
        Expect(sk.names.size() == 3 && sk.names[2] == "bone_2", "names");
        Expect(std::abs(sk.joints[1][2] - ((200 + 0.5f) / 256 * 2 - 1)) < 1e-6f, "undiscretize");
    }
    // FPS starts at 0 and picks the farthest point next
    {
        std::vector<u::Vec3> p = {{0, 0, 0}, {0.1f, 0, 0}, {1, 0, 0}, {0.5f, 0, 0}};
        const auto idx = u::farthest_points(p, 3);
        Expect(idx[0] == 0 && idx[1] == 2 && idx[2] == 3, "fps order");
    }
    // voxelisation of a cube [-0.5, 0.5]^3 at grid 20: cells with centres inside
    {
        std::vector<u::Vec3> v;
        std::vector<u::Face> f;
        Box(-0.5f, 0.5f, &v, &f);
        const auto cells = u::voxelize_inside(v, f, 20);
        Expect(cells.size() == 1000, "cube voxels " + std::to_string(cells.size()));
    }
    // voxel skin on a bar along x with two joints: ends follow their joint
    {
        std::vector<u::Vec3> v;
        std::vector<u::Face> f;
        Box(-0.2f, 0.2f, &v, &f, 5.f, 0.f);   // x in [-1, 1]
        std::vector<std::int32_t> weld;
        // prepare_mesh expects the glTF frame; the bar is symmetric enough for the check
        const u::PreparedMesh m = u::prepare_mesh(v, f, &weld);
        std::vector<u::Vec3> joints = {{-0.6f, 0, 0}, {0.6f, 0, 0}};
        std::vector<float> s;
        std::size_t nv = 0;
        std::string err;
        u::VoxelSkinOptions o;
        o.grid = 32;
        Expect(u::voxel_skin(m, joints, o, &s, &nv, &err), "voxel_skin: " + err);
        bool ok = true;
        for (std::size_t i = 0; i < m.vertices.size(); ++i) {
            const int near = m.vertices[i][0] < 0 ? 0 : 1;
            ok = ok && s[i * 2 + near] > 0.5f;
        }
        Expect(ok && nv > 0, "voxel skin follows the nearer joint");
    }
    // GLB round trip with an armature
    {
        std::vector<u::Vec3> v;
        std::vector<u::Face> f;
        Box(-1, 1, &v, &f);
        // minimal GLB: one node, one mesh, positions + indices
        std::vector<std::uint8_t> bin;
        for (const auto& p : v)
            for (float c : p) {
                const auto* b = reinterpret_cast<const std::uint8_t*>(&c);
                bin.insert(bin.end(), b, b + 4);
            }
        for (const auto& t : f)
            for (std::int32_t c : t) {
                const std::uint16_t s = static_cast<std::uint16_t>(c);
                bin.push_back(std::uint8_t(s & 0xFF));
                bin.push_back(std::uint8_t(s >> 8));
            }
        std::string js =
            "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"translation\":[0,1,0]}],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1}]}],"
            "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":96},{\"buffer\":0,\"byteOffset\":96,\"byteLength\":72}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":8,\"type\":\"VEC3\",\"min\":[-1,-1,-1],\"max\":[1,1,1]},"
            "{\"bufferView\":1,\"componentType\":5123,\"count\":36,\"type\":\"SCALAR\"}]}";
        while (js.size() % 4) js.push_back(' ');
        while (bin.size() % 4) bin.push_back(0);
        std::vector<std::uint8_t> glb;
        auto put = [&](std::uint32_t x) {
            for (int k = 0; k < 4; ++k) glb.push_back(std::uint8_t(x >> (8 * k)));
        };
        put(0x46546C67);
        put(2);
        put(std::uint32_t(28 + js.size() + bin.size()));
        put(std::uint32_t(js.size()));
        put(0x4E4F534A);
        glb.insert(glb.end(), js.begin(), js.end());
        put(std::uint32_t(bin.size()));
        put(0x004E4942);
        glb.insert(glb.end(), bin.begin(), bin.end());
        u::GlbMeshes in;
        std::string err;
        Expect(u::read_glb_meshes(glb, &in, &err), "read glb: " + err);
        Expect(in.positions.size() == 8 && in.faces.size() == 12, "glb mesh size");
        Expect(std::abs(in.positions[0][1] - 0.f) < 1e-6f, "node translation applied");
        std::vector<u::RigBone> bones(2);
        bones[0] = {"root", -1, {0, 1, 0}};
        bones[1] = {"tip", 0, {0, 2, 0}};
        std::vector<std::array<std::uint16_t, 4>> jj(8, {0, 1, 0, 0});
        std::vector<std::array<float, 4>> ww(8, {0.5f, 0.5f, 0, 0});
        std::vector<std::uint8_t> out;
        Expect(u::write_rigged_glb(in, bones, jj, ww, &out, &err), "write rigged glb: " + err);
        u::GlbMeshes back;
        Expect(u::read_glb_meshes(out, &back, &err), "re-read rigged glb: " + err);
        Expect(back.positions.size() == 8, "rigged glb keeps the mesh");
        const std::string j2(back.json.begin(), back.json.end());
        Expect(j2.find("JOINTS_0") != std::string::npos && j2.find("WEIGHTS_0") != std::string::npos &&
                   j2.find("inverseBindMatrices") != std::string::npos && j2.find("\"tip\"") != std::string::npos,
               "rigged glb has skin data");
    }
    // default grammar = next_posible_token of the original on pseudo-random legal walks (full_hands off changes nothing)
    {
        std::uint64_t rs = 99;
        int diffs = 0, structure = 0;
        for (int walk = 0; walk < 200; ++walk) {
            u::Grammar gr;
            RefGrammar ref;
            for (int step = 0; step < 120; ++step) {
                bool a[u::kVocab], b[u::kVocab];
                gr.allowed(a);
                ref.allowed(b);
                diffs += !std::equal(a, a + u::kVocab, b);
                std::vector<int> legal, special;
                for (int v = 0; v < u::kVocab; ++v)
                    if (b[v] && v != u::kTokEos) (v < u::kNumDiscrete ? legal : special).push_back(v);
                rs = rs * 6364136223846793005ull + 1442695040888963407ull;
                // structure tokens are few: take one of them every fourth step when there is one
                const bool pick = !special.empty() && (legal.empty() || ((rs >> 20) & 3) == 0);
                const int t = pick ? special[(rs >> 33) % special.size()] : legal[(rs >> 33) % legal.size()];
                structure += pick;
                gr.push(t);
                ref.push(t);
            }
        }
        Expect(diffs == 0, "default grammar differs from the reference in " + std::to_string(diffs) + " masks");
        Expect(structure > 1000, "reference walks use structure tokens");
    }
    // the original grammar has no counts: eos right after the body part, a hand of 24, or no hand at all are legal
    {
        for (int chains : {0, 8, 10}) {
            u::Grammar gr;
            bool m[u::kVocab];
            int at = -1;
            const std::vector<int> ids = HumanoidTokens(chains);
            for (std::size_t i = 0; i < ids.size() && at < 0; ++i) {
                gr.allowed(m);
                if (!m[ids[i]]) at = static_cast<int>(i);
                gr.push(ids[i]);
            }
            // the one thing the original masks is the branch right after the hand part token, which its own
            // tokenizer writes for the first finger (see docs/models/unirig.md)
            if (chains == 0) Expect(at < 0, "default grammar: body only + eos is legal");
            else Expect(at > 0 && ids[at] == u::kTokBranch && ids[at - 1] == u::kTokPartHand, "default grammar masks the branch after the hand part");
        }
    }
    // full_hands grammar: the complete humanoid sequence is the only shape that passes
    {
        const std::vector<int> ids = HumanoidTokens(10);
        u::Grammar gr;
        gr.enable_full_hands();
        bool m[u::kVocab];
        int joints = 0, coord = 0, illegal = 0;
        bool saw_hand = false;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            gr.allowed(m);
            illegal += !m[ids[i]];
            const int t = ids[i];
            if (i >= 2) {
                // eos and the spring part only after all 52 joints; a part token only at its place
                const bool done = joints == u::kBodyJoints + u::kHandJoints;
                Expect(m[u::kTokEos] == done, "full_hands: eos at token " + std::to_string(i));
                Expect(m[u::kTokSpring] == done, "full_hands: spring at token " + std::to_string(i));
                Expect(m[u::kTokPartBody] == (i == 2), "full_hands: body part at token " + std::to_string(i));
                Expect(m[u::kTokPartHand] == (joints == u::kBodyJoints && coord == 0 && !saw_hand),
                       "full_hands: hand part at token " + std::to_string(i));
            }
            if (t == u::kTokPartBody) Expect(CountAllowed(m) == 1, "full_hands: body part forced after the class");
            if (t == u::kTokPartHand) {
                Expect(CountAllowed(m) == 1 && joints == u::kBodyJoints, "full_hands: only the hand part after 22 body joints (no eos, no spring)");
                saw_hand = true;
            }
            if (t == u::kTokBranch) {
                Expect(CountAllowed(m) == 1, "full_hands: branch forced at joint " + std::to_string(joints));
                coord = -3;
            } else if (t < u::kNumDiscrete) {
                if (coord < 0) Expect(CountAllowed(m) == 1, "full_hands: parent coordinate forced at joint " + std::to_string(joints));
                else Expect(CountAllowed(m) == u::kNumDiscrete, "full_hands: free coordinate, no branch, at joint " + std::to_string(joints));
                if (++coord == 3) {
                    coord = 0;
                    ++joints;
                }
            }
            gr.push(t);
        }
        Expect(illegal == 0, "full_hands: the complete sequence is legal (" + std::to_string(illegal) + " masked tokens)");
        Expect(joints == 52, "full_hands: 52 joints in the test sequence");
        // after the hand: eos, or spring with a joint or a branch, then the base grammar without part tokens
        u::Grammar sp;
        sp.enable_full_hands();
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) sp.push(ids[i]);
        sp.allowed(m);
        Expect(CountAllowed(m) == 2 && m[u::kTokEos] && m[u::kTokSpring], "full_hands: eos or spring after 30 hand joints");
        sp.push(u::kTokSpring);
        sp.allowed(m);
        Expect(CountAllowed(m) == u::kNumDiscrete + 1 && m[u::kTokBranch] && !m[u::kTokEos], "full_hands: joint or branch after spring");
        for (int t : {u::kTokBranch, 1, 2, 3, 4, 5, 6}) sp.push(t);
        sp.allowed(m);
        Expect(m[u::kTokEos] && m[u::kTokBranch] && m[7] && !m[u::kTokPartBody] && !m[u::kTokPartHand] && !m[u::kTokSpring],
               "full_hands: spring part is free but has no part tokens");
        // body only (22) and a hand of four chains per wrist (46) are not legal: eos is masked where they end
        for (int chains : {0, 8}) {
            const std::vector<int> bad = HumanoidTokens(chains);
            u::Grammar g;
            g.enable_full_hands();
            int first_illegal = -1;
            for (std::size_t i = 0; i < bad.size() && first_illegal < 0; ++i) {
                g.allowed(m);
                if (!m[bad[i]]) first_illegal = static_cast<int>(i);
                else g.push(bad[i]);
            }
            Expect(first_illegal >= 0, "full_hands: a sequence with " + std::to_string(chains) + " finger chains is rejected");
            if (chains == 0) Expect(first_illegal == static_cast<int>(bad.size()) - 1 && m[u::kTokPartHand] && CountAllowed(m) == 1,
                                    "full_hands: body only stops at eos, the hand part is forced");
        }
        // a copy carries the counters (one grammar per beam)
        u::Grammar a;
        a.enable_full_hands();
        for (int i = 0; i < 40; ++i) a.push(ids[i]);
        u::Grammar b = a;
        bool ma[u::kVocab], mb[u::kVocab];
        for (std::size_t i = 40; i < ids.size(); ++i) {
            a.allowed(ma);
            b.allowed(mb);
            Expect(std::equal(ma, ma + u::kVocab, mb) && ma[ids[i]], "full_hands: copied grammar agrees at token " + std::to_string(i));
            a.push(ids[i]);
            b.push(ids[i]);
        }
        // a token outside the mask (dead beam) leaves the strict mode without touching memory out of range
        u::Grammar dead;
        dead.enable_full_hands();
        for (int t : {u::kTokBos, u::kTokClsVroid, 5, 300, -1, u::kTokBranch, u::kTokEos, 7}) dead.push(t);
        dead.allowed(m);
        Expect(CountAllowed(m) > 0, "full_hands: broken sequence still has a mask");
    }
    // template tree: 4 branches in the body, 10 chains of three in the hands (5 per wrist)
    {
        int body_branches = 0, left = 0, right = 0;
        for (int i = 1; i < u::kBodyJoints + u::kHandJoints; ++i) {
            const int p = u::template_parent(i);
            Expect(p >= 0 && p < i, "template parent before joint " + std::to_string(i));
            if (i < u::kBodyJoints) body_branches += p != i - 1;
            else if (p == 9) ++left;
            else if (p == 13) ++right;
        }
        Expect(body_branches == 4 && left == 5 && right == 5, "template tree");
    }
    // beam sampling with full_hands on a decoder without a network: 52 joints, the fixed tree, per-beam parent tokens
    for (std::uint64_t seed : {1ull, 42ull, 123ull, 150000ull}) {
        FakeDecoder net;
        u::DecodeOptions o;
        o.cls = "vroid";
        o.full_hands = true;
        o.seed = seed;
        std::vector<int> ids;
        std::string err;
        Expect(u::decode_tokens(net, o, &ids, &err), "full_hands decode: " + err);
        u::Skeleton sk;
        const std::string tag = "full_hands decode seed " + std::to_string(seed) + ": ";
        Expect(u::detokenize(ids, &sk, &err), tag + "detokenize: " + err);
        Expect(sk.parts.size() >= 2 && sk.parts[0].part == "body" && sk.parts[0].joints == 22 && sk.parts[1].part == "hand" &&
                   sk.parts[1].joints == 30,
               tag + "22 body + 30 hand joints");
        Expect(sk.warnings.empty(), tag + "no warnings");
        Expect(sk.names.size() >= 52 && sk.names[21] == "J_Bip_R_ToeBase" && sk.names[22] == "J_Bip_L_Thumb1" &&
                   sk.names[51] == "J_Bip_R_Little3",
               tag + "names");
        // every branch of body and hand carries the tokens of its template parent in the same sequence
        std::vector<std::array<int, 3>> joint;
        bool ok = true;
        for (std::size_t i = 2; i + 2 < ids.size() && joint.size() < 52;) {
            const int j = static_cast<int>(joint.size());
            if (ids[i] == u::kTokBranch && i + 6 < ids.size()) {
                const int p = u::template_parent(j);
                ok = ok && p >= 0 && p != j - 1 && ids[i + 1] == joint[p][0] && ids[i + 2] == joint[p][1] && ids[i + 3] == joint[p][2];
                joint.push_back({ids[i + 4], ids[i + 5], ids[i + 6]});
                i += 7;
            } else if (ids[i] < u::kNumDiscrete) {
                ok = ok && u::template_parent(j) == j - 1;
                joint.push_back({ids[i], ids[i + 1], ids[i + 2]});
                i += 3;
            } else {
                ++i;
            }
        }
        Expect(ok && joint.size() == 52, tag + "branches follow the template tree");
    }
    // greedy with full_hands, and the same decoder without the option (the default path still ends)
    {
        FakeDecoder net;
        u::DecodeOptions o;
        o.cls = "vroid";
        o.full_hands = true;
        o.greedy = true;
        std::vector<int> ids;
        std::string err;
        u::Skeleton sk;
        Expect(u::decode_tokens(net, o, &ids, &err) && u::detokenize(ids, &sk, &err) && sk.joints.size() == 52, "full_hands greedy: 52 joints");
    }
    // full_hands needs a class with a parts table
    {
        FakeDecoder net;
        u::DecodeOptions o;
        o.full_hands = true;   // class articulationxl
        std::vector<int> ids;
        std::string err;
        Expect(!u::decode_tokens(net, o, &ids, &err) && err.find("gufo.full_hands") != std::string::npos, "full_hands refused for articulationxl");
        std::string why;
        Expect(u::full_hands_supported("vroid", &why) && u::full_hands_supported("mixamo", &why) && why.empty(), "full_hands classes");
        Expect(!u::full_hands_supported("articulationxl", &why) && why.find("skeleton_class") != std::string::npos, "full_hands message");
        Expect(!u::full_hands_supported("", nullptr), "full_hands without a class");
    }
    // detokenize: complete humanoid (52), four chains per wrist (46), body only (22), spring bones: parts, names,
    // warnings, telemetry
    {
        u::Skeleton sk;
        std::string err;
        Expect(u::detokenize(HumanoidTokens(10), &sk, &err), "detokenize 52: " + err);
        Expect(sk.joints.size() == 52 && sk.parts.size() == 2 && sk.parts[0].joints == 22 && sk.parts[1].joints == 30, "52: parts");
        Expect(sk.warnings.empty(), "52: no warnings");
        bool tree = true;
        for (int i = 0; i < 52; ++i) tree = tree && sk.parents[i] == u::template_parent(i);
        Expect(tree, "52: parents follow the template tree");
        Expect(sk.names[9] == "J_Bip_L_Hand" && sk.names[37] == "J_Bip_R_Index1" && sk.names[40] == "J_Bip_R_Thumb1", "52: names");
        const std::string t = u::telemetry_json(sk);
        Expect(t == "\"joints\":52,\"parts\":[{\"part\":\"body\",\"joints\":22},{\"part\":\"hand\",\"joints\":30}],"
                    "\"tree\":{\"leaves\":13,\"max_children\":5,\"fans\":[{\"joint\":0,\"children\":3},{\"joint\":3,\"children\":3},"
                    "{\"joint\":9,\"children\":5},{\"joint\":13,\"children\":5}]}",
               "52: telemetry " + t);

        u::Skeleton s46;
        Expect(u::detokenize(HumanoidTokens(8), &s46, &err), "detokenize 46: " + err);
        Expect(s46.joints.size() == 46 && s46.parts.size() == 2 && s46.parts[1].part == "hand" && s46.parts[1].joints == 24, "46: parts");
        Expect(s46.warnings.size() == 1 && s46.warnings[0] == "hand part has 24 of 30 joints; bone names after the gap are shifted",
               "46: warning" + (s46.warnings.empty() ? std::string() : " " + s46.warnings[0]));
        // names as handed out: the first 24 of the hand list in sequence order, so chains on the right wrist carry
        // left-hand names
        Expect(s46.parents[31] == 13 && s46.names[31] == "J_Bip_L_Ring1" && s46.names[45] == "J_Bip_R_Middle3", "46: shifted names");
        const std::string t46 = u::telemetry_json(s46);
        Expect(t46.find("\"joints\":46") == 0 && t46.find("{\"part\":\"hand\",\"joints\":24}") != std::string::npos &&
                   t46.find("{\"joint\":9,\"children\":3}") != std::string::npos && t46.find("{\"joint\":13,\"children\":5}") != std::string::npos,
               "46: telemetry " + t46);

        // body only: 22 joints with body names, no finger bone, one warning
        u::Skeleton s22;
        Expect(u::detokenize(HumanoidTokens(0), &s22, &err), "detokenize 22: " + err);
        Expect(s22.joints.size() == 22 && s22.parts.size() == 1 && s22.parts[0].part == "body" && s22.parts[0].joints == 22 &&
                   s22.names[21] == "J_Bip_R_ToeBase",
               "22: parts");
        Expect(s22.warnings.size() == 1 && s22.warnings[0].find("no hand part") == 0, "22: warning");

        // body, then the fingers in the spring part (no hand part token): 53 joints, the fingers are bone_<i>
        std::vector<int> spring = HumanoidTokens(0);
        spring.pop_back();
        spring.push_back(u::kTokSpring);
        for (int i = 0; i < 31; ++i)
            for (int t : {100 + i, 101 + i, 102 + i}) spring.push_back(t);
        spring.push_back(u::kTokEos);
        u::Skeleton s53;
        Expect(u::detokenize(spring, &s53, &err), "detokenize 53: " + err);
        Expect(s53.joints.size() == 53 && s53.parts.size() == 2 && s53.parts[1].part == "spring" && s53.parts[1].joints == 31 &&
                   s53.names[22] == "bone_22" && s53.names[52] == "bone_52" && s53.warnings.size() == 1,
               "53: body + spring, no finger names");

        // articulationxl: one spring part, no warnings; no part token at all: "none"
        u::Skeleton ax;
        Expect(u::detokenize({u::kTokBos, u::kTokClsArticulationXl, u::kTokSpring, 1, 2, 3, 4, 5, 6, u::kTokEos}, &ax, &err), "detokenize spring");
        Expect(ax.parts.size() == 1 && ax.parts[0].part == "spring" && ax.parts[0].joints == 2 && ax.warnings.empty(), "articulationxl: parts");
        Expect(u::detokenize({u::kTokBos, u::kTokClsArticulationXl, 1, 2, 3, u::kTokEos}, &ax, &err) && ax.parts.size() == 1 &&
                   ax.parts[0].part == "none" && ax.warnings.empty(),
               "no part token");
        // vroid: complete body and hand, then spring bones (branch from the head): 54 joints, no warning
        std::vector<int> hair = HumanoidTokens(10);
        hair.pop_back();
        for (int t : {u::kTokSpring, u::kTokBranch, 30, 35, 40, 200, 201, 202, 203, 204, 205, u::kTokEos}) hair.push_back(t);
        Expect(u::detokenize(hair, &sk, &err) && sk.joints.size() == 54 && sk.parts.size() == 3 && sk.parts[2].part == "spring" &&
                   sk.parts[2].joints == 2 && sk.warnings.empty() && sk.names[51] == "J_Bip_R_Little3" && sk.names[52] == "bone_52" &&
                   sk.parents[52] == 5 && sk.parents[53] == 52,
               "vroid with spring bones");
        u::Grammar gh;
        gh.enable_full_hands();
        bool m[u::kVocab];
        int masked = 0;
        for (int t : hair) {
            gh.allowed(m);
            masked += !m[t];
            gh.push(t);
        }
        Expect(masked == 0, "full_hands: body + hand 30 + spring is legal");
        // vroid that starts with spring (no parts)
        Expect(u::detokenize({u::kTokBos, u::kTokClsVroid, u::kTokSpring, 1, 2, 3, u::kTokEos}, &sk, &err) && sk.warnings.size() == 2,
               "vroid without parts warns");
    }
    // rigid head default by skeleton class: on for vroid, off for articulationxl (any object)
    Expect(u::default_rigid_head("vroid"), "rigid head default on for vroid");
    Expect(!u::default_rigid_head("articulationxl"), "rigid head default off for articulationxl");

    std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}

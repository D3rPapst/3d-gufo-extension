// UniRig skeleton tokens and decoding (see skeleton.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/skeleton.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

#include "src/models/unirig/prep.hpp"

namespace gufo::unirig {
namespace {

// configs/skeleton/vroid.yaml and mixamo.yaml (parts body / hand)
const std::vector<std::string> kVroidBody = {
    "J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest", "J_Bip_C_Neck", "J_Bip_C_Head",
    "J_Bip_L_Shoulder", "J_Bip_L_UpperArm", "J_Bip_L_LowerArm", "J_Bip_L_Hand", "J_Bip_R_Shoulder",
    "J_Bip_R_UpperArm", "J_Bip_R_LowerArm", "J_Bip_R_Hand", "J_Bip_L_UpperLeg", "J_Bip_L_LowerLeg",
    "J_Bip_L_Foot", "J_Bip_L_ToeBase", "J_Bip_R_UpperLeg", "J_Bip_R_LowerLeg", "J_Bip_R_Foot", "J_Bip_R_ToeBase"};
const std::vector<std::string> kVroidHand = {
    "J_Bip_L_Thumb1", "J_Bip_L_Thumb2", "J_Bip_L_Thumb3", "J_Bip_L_Index1", "J_Bip_L_Index2", "J_Bip_L_Index3",
    "J_Bip_L_Middle1", "J_Bip_L_Middle2", "J_Bip_L_Middle3", "J_Bip_L_Ring1", "J_Bip_L_Ring2", "J_Bip_L_Ring3",
    "J_Bip_L_Little1", "J_Bip_L_Little2", "J_Bip_L_Little3", "J_Bip_R_Index1", "J_Bip_R_Index2", "J_Bip_R_Index3",
    "J_Bip_R_Thumb1", "J_Bip_R_Thumb2", "J_Bip_R_Thumb3", "J_Bip_R_Middle1", "J_Bip_R_Middle2", "J_Bip_R_Middle3",
    "J_Bip_R_Ring1", "J_Bip_R_Ring2", "J_Bip_R_Ring3", "J_Bip_R_Little1", "J_Bip_R_Little2", "J_Bip_R_Little3"};
const std::vector<std::string> kMixamoBody = {
    "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head",
    "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
    "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
    "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase"};
const std::vector<std::string> kMixamoHand = {
    "mixamorig:LeftHandThumb1", "mixamorig:LeftHandThumb2", "mixamorig:LeftHandThumb3", "mixamorig:LeftHandIndex1",
    "mixamorig:LeftHandIndex2", "mixamorig:LeftHandIndex3", "mixamorig:LeftHandMiddle1", "mixamorig:LeftHandMiddle2",
    "mixamorig:LeftHandMiddle3", "mixamorig:LeftHandRing1", "mixamorig:LeftHandRing2", "mixamorig:LeftHandRing3",
    "mixamorig:LeftHandPinky1", "mixamorig:LeftHandPinky2", "mixamorig:LeftHandPinky3", "mixamorig:RightHandIndex1",
    "mixamorig:RightHandIndex2", "mixamorig:RightHandIndex3", "mixamorig:RightHandThumb1", "mixamorig:RightHandThumb2",
    "mixamorig:RightHandThumb3", "mixamorig:RightHandMiddle1", "mixamorig:RightHandMiddle2", "mixamorig:RightHandMiddle3",
    "mixamorig:RightHandRing1", "mixamorig:RightHandRing2", "mixamorig:RightHandRing3", "mixamorig:RightHandPinky1",
    "mixamorig:RightHandPinky2", "mixamorig:RightHandPinky3"};

bool is_cls(int t) { return t == kTokClsNone || t == kTokClsVroid || t == kTokClsMixamo || t == kTokClsArticulationXl; }
bool is_part(int t) { return t == kTokSpring || t == kTokPartBody || t == kTokPartHand; }

float undiscretize(int t) { return (static_cast<float>(t) + 0.5f) / kNumDiscrete * 2.0f - 1.0f; }

using V3 = std::array<float, 3>;
double sqdist(const V3& a, const V3& b) {
    double s = 0;
    for (int k = 0; k < 3; ++k) s += double(a[k] - b[k]) * double(a[k] - b[k]);
    return s;
}

}  // namespace

int class_token(const std::string& cls) {
    if (cls == "vroid") return kTokClsVroid;
    if (cls == "mixamo") return kTokClsMixamo;
    if (cls == "articulationxl") return kTokClsArticulationXl;
    return kTokClsNone;
}

int template_parent(int i) {
    // body: hips, spine, chest, upper chest, neck, head, L shoulder .. hand, R shoulder .. hand, L leg, R leg
    static constexpr int kBody[kBodyJoints] = {-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20};
    if (i < 0 || i >= kBodyJoints + kHandJoints) return -1;
    if (i < kBodyJoints) return kBody[i];
    const int k = i - kBodyJoints;
    if (k % 3 != 0) return i - 1;
    return k < kHandJoints / 2 ? 9 : 13;   // left hand: the first five chains, right hand: the last five
}

bool full_hands_supported(const std::string& cls, std::string* message) {
    if (has_parts_table(cls)) return true;
    if (message)
        *message = "gufo.full_hands needs gufo.skeleton_class \"vroid\": the class \"" + cls +
                   "\" has no fixed joint list, so a complete hand cannot be enforced";
    return false;
}

void Grammar::push(int id) {
    if (!strict_) {
        push_base(id);
        return;
    }
    if (id < 0 || id >= kVocab) {
        strict_state_ = kSBroken;
        return;
    }
    bool ok[kVocab];
    allowed(ok);
    if (!ok[id]) strict_state_ = kSBroken;
    switch (strict_state_) {
        case kSPrefix:
            push_base(id);
            if (is_cls(id)) strict_state_ = kSBody;
            break;
        case kSBody:
            strict_state_ = kSJoint;
            break;
        case kSJoint:
            coord_ = 0;
            if (id == kTokBranch) {
                strict_state_ = kSParent;
                break;
            }
            strict_state_ = kSCoord;
            [[fallthrough]];
        case kSCoord:
            if (joint_ < kBodyJoints) body_[joint_][coord_] = static_cast<std::uint8_t>(id);
            if (++coord_ < 3) break;
            ++joint_;
            strict_state_ = joint_ == kBodyJoints ? kSHand : joint_ == kBodyJoints + kHandJoints ? kSAfterHand : kSJoint;
            break;
        case kSParent:
            if (++coord_ == 3) {
                coord_ = 0;
                strict_state_ = kSCoord;
            }
            break;
        case kSHand:
            strict_state_ = kSJoint;
            break;
        case kSAfterHand:
            strict_state_ = kSSpringFirst;   // eos ends the sequence
            break;
        case kSSpringFirst:
            state_ = id == kTokBranch ? kJoint : kJoint2;
            strict_state_ = kSSpring;
            break;
        case kSSpring:
        case kSBroken:
            push_base(id);
            break;
    }
}

void Grammar::allowed(bool* m) const {
    if (strict_) allowed_strict(m);
    else allowed_base(m);
}

void Grammar::allowed_strict(bool* m) const {
    std::fill(m, m + kVocab, false);
    switch (strict_state_) {
        case kSPrefix:
        case kSBroken:
            allowed_base(m);
            break;
        case kSBody:
            m[kTokPartBody] = true;
            break;
        case kSJoint:
            if (template_parent(joint_) != joint_ - 1) m[kTokBranch] = true;
            else std::fill(m, m + kNumDiscrete, true);
            break;
        case kSParent:
            m[body_[template_parent(joint_)][coord_]] = true;
            break;
        case kSCoord:
            std::fill(m, m + kNumDiscrete, true);
            break;
        case kSHand:
            m[kTokPartHand] = true;
            break;
        case kSAfterHand:
            m[kTokSpring] = m[kTokEos] = true;
            break;
        case kSSpringFirst:
            std::fill(m, m + kNumDiscrete, true);
            m[kTokBranch] = true;
            break;
        case kSSpring:
            allowed_base(m);
            m[kTokSpring] = m[kTokPartBody] = m[kTokPartHand] = false;
            break;
    }
}

void Grammar::push_base(int id) {
    switch (state_) {
        case kBos: state_ = kClsPartJoint; break;
        case kClsPartJoint:
            if (id < kNumDiscrete) state_ = kJoint2;
            else if (is_cls(id)) state_ = kPartJoint;
            else state_ = kJoint;
            break;
        case kPartJoint: state_ = id < kNumDiscrete ? kJoint2 : kPartJoint; break;
        case kJoint2: state_ = kJoint3; break;
        case kJoint3: state_ = kBranchPartJoint; break;
        case kBranchPartJoint:
            if (id == kTokBranch) state_ = kJoint;
            else if (id < kNumDiscrete) state_ = kJoint2;
            else state_ = kJoint;
            break;
        case kJoint: state_ = kJoint2; break;
    }
}

void Grammar::allowed_base(bool* m) const {
    std::fill(m, m + kVocab, false);
    auto joints = [&] { std::fill(m, m + kNumDiscrete, true); };
    auto parts = [&] { m[kTokSpring] = m[kTokPartBody] = m[kTokPartHand] = true; };
    switch (state_) {
        case kBos: m[kTokBos] = true; break;
        case kClsPartJoint:
            m[kTokClsNone] = m[kTokClsVroid] = m[kTokClsMixamo] = m[kTokClsArticulationXl] = true;
            parts();
            joints();
            break;
        case kPartJoint:
            parts();
            joints();
            m[kTokEos] = true;
            break;
        case kJoint2:
        case kJoint3:
        case kJoint: joints(); break;
        case kBranchPartJoint:
            joints();
            parts();
            m[kTokBranch] = true;
            m[kTokEos] = true;
            break;
    }
}

bool detokenize(const std::vector<int>& in, Skeleton* out, std::string* error) {
    auto fail = [&](const std::string& e) {
        if (error) *error = e;
        return false;
    };
    if (in.empty() || in[0] != kTokBos) return fail("first token is not bos");
    std::size_t end = in.size();
    while (end > 0 && in[end - 1] == kTokPad) --end;
    if (end == 0 || in[end - 1] != kTokEos) return fail("last token is not eos");
    const std::vector<int> ids(in.begin() + 1, in.begin() + (end - 1));
    std::vector<V3> joints, pj;
    std::map<int, V3> tails;
    std::vector<int> parts;   // part tokens in order (spring included)
    std::vector<Skeleton::Part> counts;
    bool branch = false, have_last = false;
    V3 last{};
    int num = 0, cls = -1;
    for (std::size_t i = 0; i < ids.size();) {
        const int t = ids[i];
        if (t < kNumDiscrete) {
            V3 cur;
            if (branch) {
                if (i + 6 > ids.size()) return fail("truncated branch");
                V3 p;
                for (int k = 0; k < 3; ++k) p[k] = undiscretize(ids[i + k]);
                for (int k = 0; k < 3; ++k) cur[k] = undiscretize(ids[i + 3 + k]);
                joints.push_back(cur);
                pj.push_back(p);
                i += 6;
            } else {
                if (i + 3 > ids.size()) return fail("truncated joint");
                for (int k = 0; k < 3; ++k) cur[k] = undiscretize(ids[i + k]);
                joints.push_back(cur);
                if (pj.empty()) pj.push_back(cur);
                else {
                    if (!have_last) return fail("joint without parent");
                    pj.push_back(last);
                }
                i += 3;
            }
            if (have_last) tails[num - 1] = cur;
            last = cur;
            have_last = true;
            ++num;
            if (counts.empty()) counts.push_back({"none", 0});
            ++counts.back().joints;
            branch = false;
        } else if (t == kTokBranch) {
            branch = true;
            have_last = false;
            ++i;
        } else if (is_part(t)) {
            parts.push_back(t);
            counts.push_back({t == kTokSpring ? "spring" : t == kTokPartBody ? "body" : "hand", 0});
            ++i;
        } else if (t == kTokClsVroid || t == kTokClsMixamo || t == kTokClsArticulationXl) {
            cls = t;
            ++i;
        } else if (t == kTokClsNone) {
            cls = -1;
            ++i;
        } else {
            return fail("unexpected token " + std::to_string(t));
        }
    }
    if (joints.empty()) return fail("no joints");
    // make_skeleton(convert_leaf_bones_to_tails=False, extrude_tail_for_leaf=True, extrude_tail_for_branch=True)
    const int J = static_cast<int>(joints.size());
    std::vector<int> parent(J, -1);
    std::vector<V3> head(J);   // bones[i, 3:] = joints[i]
    for (int i = 1; i < J; ++i) {
        double best = 999999;
        int pid = -1;
        for (int j = i - 1; j >= 0; --j) {
            const double d = sqdist(joints[j], pj[i]);
            if (d < best) {
                pid = j;
                best = d;
            }
        }
        parent[i] = pid;
    }
    std::vector<std::vector<int>> children(J);
    for (int i = 0; i < J; ++i)
        if (parent[i] >= 0) children[parent[i]].push_back(i);
    constexpr float kExtrude = 0.5f;
    for (int i = 0; i < J; ++i) {
        if (!children[i].empty()) continue;
        V3 d{0, 0, 1};
        if (parent[i] >= 0) {
            for (int k = 0; k < 3; ++k) d[k] = joints[i][k] - joints[parent[i]][k];
            if (std::sqrt(sqdist(joints[i], joints[parent[i]])) <= 1e-9) d = {0, 0, 1};
        } else {
            // root leaf: bones[pid] with pid None is bones[-1] in numpy; a lone root has d = 0
            const int p = J - 1;
            for (int k = 0; k < 3; ++k) d[k] = joints[i][k] - joints[p][k];
            if (std::sqrt(sqdist(joints[i], joints[p])) <= 1e-9) d = {0, 0, 1};
        }
        V3 t;
        for (int k = 0; k < 3; ++k) t[k] = joints[i][k] + d[k] * kExtrude;
        tails[i] = t;
    }
    for (int i = 0; i < J; ++i) {
        if (children[i].size() <= 1) continue;
        V3 t;
        if (parent[i] < 0) {
            double av = 0;
            for (int c : children[i]) av += std::sqrt(sqdist(joints[i], joints[c]));
            av /= static_cast<double>(children[i].size());
            // d = bones[i, 3:] + (0, 0, s * av); tail = bones[i, 3:] + d * s (as in make_skeleton)
            V3 d = joints[i];
            d[2] += static_cast<float>(kExtrude * av);
            for (int k = 0; k < 3; ++k) t[k] = joints[i][k] + d[k] * kExtrude;
        } else {
            V3 d;
            for (int k = 0; k < 3; ++k) d[k] = joints[i][k] - joints[parent[i]][k];
            if (std::sqrt(sqdist(joints[i], joints[parent[i]])) <= 1e-9) d = {0, 0, 1};
            for (int k = 0; k < 3; ++k) t[k] = joints[i][k] + d[k] * kExtrude;
        }
        tails[i] = t;
    }
    for (int i = 0; i < J; ++i)
        if (children[i].size() == 1) tails[i] = joints[children[i][0]];
    out->joints = joints;
    out->parents = parent;
    out->tails.resize(J);
    for (int i = 0; i < J; ++i) out->tails[i] = tails.count(i) ? tails[i] : joints[i];
    out->cls = cls == kTokClsVroid ? "vroid" : cls == kTokClsMixamo ? "mixamo" : cls == kTokClsArticulationXl ? "articulationxl" : "";
    out->names.clear();
    for (int p : parts) {
        if (p == kTokSpring) continue;
        const std::vector<std::string>* tab = nullptr;
        if (out->cls == "vroid") tab = p == kTokPartBody ? &kVroidBody : &kVroidHand;
        if (out->cls == "mixamo") tab = p == kTokPartBody ? &kMixamoBody : &kMixamoHand;
        if (tab) out->names.insert(out->names.end(), tab->begin(), tab->end());
    }
    if (static_cast<int>(out->names.size()) > J) out->names.resize(J);   // original asserts here
    for (int i = static_cast<int>(out->names.size()); i < J; ++i) out->names.push_back("bone_" + std::to_string(i));
    // The names above are handed out in sequence order whatever the parts hold: a part that is short or long, missing
    // or repeated shifts every name after it.
    out->parts = counts;
    out->warnings.clear();
    if (has_parts_table(out->cls)) {
        int body = 0, hand = 0;
        for (const auto& c : counts) {
            if (c.part == "spring") continue;
            if (c.part == "none") {
                if (c.joints) out->warnings.push_back(std::to_string(c.joints) + " joints before the first part token; bone names are shifted");
                continue;
            }
            const int want = c.part == "body" ? kBodyJoints : kHandJoints;
            int& seen = c.part == "body" ? body : hand;
            if (++seen > 1) out->warnings.push_back(c.part + " part appears more than once; bone names are shifted");
            if (c.joints != want)
                out->warnings.push_back(c.part + " part has " + std::to_string(c.joints) + " of " + std::to_string(want) +
                                        " joints; bone names after the gap are shifted");
        }
        if (body == 0) out->warnings.push_back("no body part in the sequence; no " + out->cls + " body names");
        if (hand == 0) out->warnings.push_back("no hand part in the sequence; no finger bones with " + out->cls + " names");
    }
    return true;
}

std::string telemetry_json(const Skeleton& sk) {
    const int J = static_cast<int>(sk.joints.size());
    std::vector<int> nchild(J, 0);
    for (int j = 0; j < J; ++j)
        if (sk.parents[j] >= 0) ++nchild[sk.parents[j]];
    int leaves = 0, most = 0;
    std::string fans;
    for (int j = 0; j < J; ++j) {
        leaves += nchild[j] == 0;
        most = std::max(most, nchild[j]);
        if (nchild[j] >= 3)
            fans += std::string(fans.empty() ? "" : ",") + "{\"joint\":" + std::to_string(j) + ",\"children\":" +
                    std::to_string(nchild[j]) + "}";
    }
    std::string parts;
    for (const auto& p : sk.parts)
        parts += std::string(parts.empty() ? "" : ",") + "{\"part\":\"" + p.part + "\",\"joints\":" + std::to_string(p.joints) + "}";
    return "\"joints\":" + std::to_string(J) + ",\"parts\":[" + parts + "],\"tree\":{\"leaves\":" + std::to_string(leaves) +
           ",\"max_children\":" + std::to_string(most) + ",\"fans\":[" + fans + "]}";
}

// ------------------------------------------------------------------------------------------------
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

struct Beam {
    std::vector<int> seq;   // generated tokens
    Grammar grammar;
    double score = 0;
};

// HF logits processors on one row of log-probabilities (beam sampling) or raw logits (greedy).
void process_row(float* s, const Beam& b, const DecodeOptions& o, bool warp) {
    // RepetitionPenaltyLogitsProcessor over the generated tokens
    std::vector<char> seen(kVocab, 0);
    for (int t : b.seq) seen[t] = 1;
    for (int v = 0; v < kVocab; ++v)
        if (seen[v]) s[v] = s[v] < 0 ? s[v] * o.repetition_penalty : s[v] / o.repetition_penalty;
    // VocabSwitchingLogitsProcessor
    bool allowed[kVocab];
    b.grammar.allowed(allowed);
    for (int v = 0; v < kVocab; ++v)
        if (!allowed[v]) s[v] = kNegInf;
    if (!warp) return;
    for (int v = 0; v < kVocab; ++v) s[v] /= o.temperature;
    // TopKLogitsWarper (top_k = max(top_k, min_tokens_to_keep = 2))
    const int k = std::min(std::max(o.top_k, 2), kVocab);
    std::vector<float> sorted(s, s + kVocab);
    std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<float>());
    const float kth = sorted[k - 1];
    for (int v = 0; v < kVocab; ++v)
        if (s[v] < kth) s[v] = kNegInf;
    // TopPLogitsWarper (ascending sort, remove cumulative <= 1 - p, keep the last 2)
    std::vector<int> idx(kVocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int c) { return s[a] < s[c]; });
    float mx = kNegInf;
    for (int v = 0; v < kVocab; ++v) mx = std::max(mx, s[v]);
    if (!std::isfinite(mx)) return;
    double z = 0;
    for (int v = 0; v < kVocab; ++v) z += std::exp(double(s[v]) - mx);
    double cum = 0;
    std::vector<char> remove(kVocab, 0);
    for (int r = 0; r < kVocab; ++r) {
        cum += std::exp(double(s[idx[r]]) - mx) / z;
        if (cum <= 1.0 - o.top_p) remove[r] = 1;
    }
    for (int r = kVocab - 2; r < kVocab; ++r) remove[r] = 0;
    for (int r = 0; r < kVocab; ++r)
        if (remove[r]) s[idx[r]] = kNegInf;
}

void log_softmax(float* s, int n) {
    float mx = kNegInf;
    for (int i = 0; i < n; ++i) mx = std::max(mx, s[i]);
    double z = 0;
    for (int i = 0; i < n; ++i) z += std::exp(double(s[i]) - mx);
    const float lz = static_cast<float>(std::log(z)) + mx;
    for (int i = 0; i < n; ++i) s[i] -= lz;
}

bool decode_greedy(TokenDecoder& net, const DecodeOptions& o, std::vector<int>* ids, std::string* error) {
    Beam b;
    if (o.full_hands) b.grammar.enable_full_hands();
    b.grammar.push(kTokBos);
    b.grammar.push(class_token(o.cls));
    std::vector<float> logits;
    if (!net.Prefill(&logits, error)) return false;
    for (int step = 0; step < o.max_new_tokens; ++step) {
        if (o.cancel && o.cancel->load()) {
            if (error) *error = "the job was cancelled";
            return false;
        }
        process_row(logits.data(), b, o, false);
        int best = 0;
        for (int v = 1; v < kVocab; ++v)
            if (logits[v] > logits[best]) best = v;
        b.seq.push_back(best);
        b.grammar.push(best);
        if (o.progress) o.progress(step + 1, o.max_new_tokens);
        if (best == kTokEos) break;
        if (step + 1 >= o.max_new_tokens) break;
        if (!net.Step({0}, {best}, &logits, error)) return false;
    }
    ids->assign({kTokBos, class_token(o.cls)});
    ids->insert(ids->end(), b.seq.begin(), b.seq.end());
    return true;
}

}  // namespace

bool decode_tokens(TokenDecoder& net, const DecodeOptions& o, std::vector<int>* ids, std::string* error) {
    if (o.full_hands && !full_hands_supported(o.cls, error)) return false;
    if (o.greedy) return decode_greedy(net, o, ids, error);
    const int B = std::max(1, o.beams), K = 2 * B;   // beams_to_keep = max(2, 1 + #eos) * beams
    Random rng(o.seed);
    std::vector<Beam> run(B);
    for (int b = 0; b < B; ++b) {
        if (o.full_hands) run[b].grammar.enable_full_hands();
        run[b].grammar.push(kTokBos);
        run[b].grammar.push(class_token(o.cls));
        run[b].score = b == 0 ? 0.0 : -1e9;
    }
    std::vector<Beam> fin(B);
    std::vector<char> fin_done(B, 0);
    for (auto& f : fin) f.score = -1e9;
    bool heuristic_open = true;
    std::vector<float> prefix_logits, logits;
    if (!net.Prefill(&prefix_logits, error)) return false;
    logits.resize(std::size_t(B) * kVocab);
    for (int b = 0; b < B; ++b) std::copy(prefix_logits.begin(), prefix_logits.end(), logits.begin() + std::size_t(b) * kVocab);
    for (int cur = 0;; ++cur) {
        if (o.cancel && o.cancel->load()) {
            if (error) *error = "the job was cancelled";
            return false;
        }
        // processed log-probs + beam scores
        std::vector<double> acc(std::size_t(B) * kVocab);
        for (int b = 0; b < B; ++b) {
            float* row = logits.data() + std::size_t(b) * kVocab;
            log_softmax(row, kVocab);
            process_row(row, run[b], o, true);
            for (int v = 0; v < kVocab; ++v) acc[std::size_t(b) * kVocab + v] = double(row[v]) + run[b].score;
        }
        // torch.multinomial(softmax(acc), K) without replacement: top-K of p / Exp(1)
        double mx = -std::numeric_limits<double>::infinity();
        for (double a : acc) mx = std::max(mx, a);
        std::vector<std::pair<double, int>> keys(acc.size());
        for (std::size_t i = 0; i < acc.size(); ++i) {
            const double p = std::isfinite(acc[i]) ? std::exp(acc[i] - mx) : 0.0;
            const double e = -std::log(1.0 - rng.uniform());
            keys[i] = {p > 0 ? p / std::max(e, 1e-300) : 0.0, static_cast<int>(i)};
        }
        std::partial_sort(keys.begin(), keys.begin() + K, keys.end(), [](const auto& a, const auto& c) {
            return a.first != c.first ? a.first > c.first : a.second < c.second;
        });
        struct Cand {
            double logp;
            int beam, token;
            bool hit;
        };
        std::vector<Cand> cand(K);
        for (int k = 0; k < K; ++k) {
            const int idx = keys[k].second;
            cand[k].beam = idx / kVocab;
            cand[k].token = idx % kVocab;
            cand[k].logp = acc[idx];
            cand[k].hit = cand[k].token == kTokEos || cur + 1 >= o.max_new_tokens;
        }
        // running beams for the next step: top-B of logp (-1e9 for finished)
        std::vector<int> order(K);
        std::iota(order.begin(), order.end(), 0);
        auto run_score = [&](int k) { return cand[k].logp + (cand[k].hit ? -1e9 : 0.0); };
        std::stable_sort(order.begin(), order.end(), [&](int a, int c) { return run_score(a) > run_score(c); });
        // finished beams: the first B sampled candidates that hit a stop criterion
        std::vector<std::pair<double, int>> merged;   // score, source (< B: old finished, else candidate)
        for (int b = 0; b < B; ++b) merged.push_back({fin[b].score, b});
        for (int k = 0; k < K; ++k) {
            double s = cand[k].logp / double(cur + 1);   // length_penalty 1
            if (!heuristic_open) s += -1e9;
            if (!(cand[k].hit && k < B)) s += -1e9;
            merged.push_back({s, B + k});
        }
        std::vector<int> mo(merged.size());
        std::iota(mo.begin(), mo.end(), 0);
        std::stable_sort(mo.begin(), mo.end(), [&](int a, int c) { return merged[a].first > merged[c].first; });
        std::vector<Beam> nfin(B);
        std::vector<char> ndone(B, 0);
        for (int b = 0; b < B; ++b) {
            const auto& m = merged[mo[b]];
            if (m.second < B) {
                nfin[b] = fin[m.second];
                ndone[b] = fin_done[m.second];
            } else {
                const Cand& c = cand[m.second - B];
                nfin[b] = run[c.beam];
                nfin[b].seq.push_back(c.token);
                ndone[b] = c.hit && (m.second - B) < B;
            }
            nfin[b].score = m.first;
        }
        std::vector<Beam> nrun(B);
        std::vector<int> parents(B), tokens(B);
        bool all_hit = true;
        for (int k = 0; k < K; ++k) all_hit = all_hit && cand[k].hit;
        for (int b = 0; b < B; ++b) {
            const Cand& c = cand[order[b]];
            nrun[b] = run[c.beam];
            nrun[b].seq.push_back(c.token);
            nrun[b].grammar.push(c.token);
            nrun[b].score = run_score(order[b]);
            parents[b] = c.beam;
            tokens[b] = c.token;
        }
        run = std::move(nrun);
        fin = std::move(nfin);
        fin_done = std::move(ndone);
        // _check_early_stop_heuristic (early_stopping False, length_penalty 1)
        const int len = cur + 1;
        const double best_running = run[0].score / double(len);
        double worst_fin = 1e300;
        for (const auto& f : fin) worst_fin = std::min(worst_fin, f.score);
        bool improvable = false;
        for (int b = 0; b < B; ++b) improvable = improvable || best_running > (fin_done[b] ? worst_fin : -1e9);
        heuristic_open = heuristic_open && improvable;
        if (o.progress) o.progress(len, o.max_new_tokens);
        if (!heuristic_open || all_hit) break;
        if (!net.Step(parents, tokens, &logits, error)) return false;
    }
    const Beam& best = fin_done[0] ? fin[0] : run[0];
    ids->assign({kTokBos, class_token(o.cls)});
    ids->insert(ids->end(), best.seq.begin(), best.seq.end());
    if (ids->back() != kTokEos) ids->push_back(kTokEos);
    return true;
}

}  // namespace gufo::unirig

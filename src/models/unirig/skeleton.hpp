// UniRig skeleton tokens (tokenizer_part, 256 coordinate steps in [-1, 1]): the grammar the decoder is
// constrained to (VocabSwitchingLogitsProcessor + next_posible_token), detokenisation with
// make_skeleton (parents, tails), bone names (vroid / mixamo parts tables) and the decoding loops
// of Hugging Face generate() the original uses: beam sampling (15 beams, top-k 5, top-p 0.95,
// temperature 1.5, repetition penalty 3 on the log-softmax) and greedy decoding (for parity checks).
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gufo::unirig {

inline constexpr int kNumDiscrete = 256;
inline constexpr int kTokBranch = 256, kTokBos = 257, kTokEos = 258, kTokPad = 259, kTokSpring = 260;
inline constexpr int kTokPartBody = 261, kTokPartHand = 262, kTokClsNone = 263;
inline constexpr int kTokClsVroid = 264, kTokClsMixamo = 265, kTokClsArticulationXl = 266;
inline constexpr int kVocab = 267;

int class_token(const std::string& cls);   // unknown -> kTokClsNone

// Classes with a parts table (configs/skeleton/<class>.yaml): body 22 joints, hand 30 joints.
inline constexpr int kBodyJoints = 22, kHandJoints = 30;
inline bool has_parts_table(const std::string& cls) { return cls == "vroid" || cls == "mixamo"; }
// Parent of joint i (0 .. 51, body then hand) in the order of the parts table; -1 for the root. The tree is the same
// for vroid and mixamo: spine chain, shoulders on the upper chest, legs on the hips, five chains of three per hand.
int template_parent(int i);
// Request check of the full_hands option: false + the message for the client when the class has no parts table.
// Inline: the provider checks requests with it and does not link the UniRig library.
inline bool full_hands_supported(const std::string& cls, std::string* message) {
    if (has_parts_table(cls)) return true;
    if (message)
        *message = "gufo.full_hands needs gufo.skeleton_class \"vroid\": the class \"" + cls +
                   "\" has no fixed joint list, so a complete hand cannot be enforced";
    return false;
}

// Incremental grammar state of tokenizer_part.next_posible_token, fed with bos, class token, ...
//
// full_hands (an addition, see docs/models/unirig.md): for a class with a parts table the grammar follows the
// sequence the tokenizer writes for a complete humanoid (Order.arrange_names + Asset.get_tokenize_input):
// class, body part, 22 joints, hand part, 30 joints, then eos or the spring part with free bones. Inside the two
// parts the tree is fixed (template_parent): a branch token exactly where the parent is not the previous joint, and
// its three parent coordinates are the tokens of that parent joint. Enable it before the first push. The state is
// plain data, so a copy (one grammar per beam) carries its counters.
class Grammar {
public:
    void enable_full_hands() { strict_ = true; }
    void push(int token);
    // mask[v] = true when token v may come next
    void allowed(bool* mask) const;

private:
    void allowed_base(bool* mask) const;
    void allowed_strict(bool* mask) const;
    void push_base(int token);

    enum State { kBos, kClsPartJoint, kPartJoint, kJoint2, kJoint3, kBranchPartJoint, kJoint } state_ = kBos;
    // full_hands
    enum Strict : std::uint8_t {
        kSPrefix,       // bos and class token: base grammar
        kSBody,         // expect the body part token
        kSJoint,        // expect the next joint of the part: a branch token or the first coordinate
        kSParent,       // inside a branch: parent coordinate coord_ (forced)
        kSCoord,        // joint coordinate coord_
        kSHand,         // expect the hand part token
        kSAfterHand,    // expect spring or eos
        kSSpringFirst,  // after the spring token: a joint or a branch
        kSSpring,       // spring part: base grammar without part tokens
        kSBroken        // a token outside the mask was pushed (dead beam): base grammar
    };
    bool strict_ = false;
    Strict strict_state_ = kSPrefix;
    std::uint8_t coord_ = 0;
    std::uint8_t joint_ = 0;                               // joints finished in body + hand
    std::array<std::array<std::uint8_t, 3>, kBodyJoints> body_{};   // tokens of the body joints (branch parents)
};

struct Skeleton {
    std::vector<std::array<float, 3>> joints;   // normalised frame ([-1, 1], Blender Z up)
    std::vector<std::array<float, 3>> tails;
    std::vector<int> parents;                    // -1 = root
    std::vector<std::string> names;
    std::string cls;                             // "" = none
    // Joints per part token in sequence order ("body", "hand", "spring"; "none" for joints before any part token).
    struct Part {
        std::string part;
        int joints = 0;
    };
    std::vector<Part> parts;
    // e.g. "hand part has 24 of 30 joints; bone names after the gap are shifted" (classes with a parts table)
    std::vector<std::string> warnings;
};

// Telemetry members of a skeleton without the surrounding braces: "joints":n,"parts":[{"part":"body","joints":22},
// ...],"tree":{"leaves":n,"max_children":n,"fans":[{"joint":i,"children":n},...]} (fans: joints with 3 or more children).
std::string telemetry_json(const Skeleton& sk);

// ids: bos, class, ..., eos (trailing pads allowed). false + error for malformed sequences.
bool detokenize(const std::vector<int>& ids, Skeleton* out, std::string* error);

// The network side of decoding. Prefill runs the prefix (condition + bos + class) and returns the
// logits [kVocab] after it. Step appends tokens[b] to the sequence of running beam parents[b] of
// the previous step (all 0 in the first step) for every new beam b and returns logits [B, kVocab].
class TokenDecoder {
public:
    virtual ~TokenDecoder() = default;
    virtual bool Prefill(std::vector<float>* logits, std::string* error) = 0;
    virtual bool Step(const std::vector<int>& parents, const std::vector<int>& tokens, std::vector<float>* logits,
                      std::string* error) = 0;
};

struct DecodeOptions {
    std::string cls = "articulationxl";
    int max_new_tokens = 2048;
    bool greedy = false;   // HF greedy (num_beams 1, no sampling): parity checks only
    int beams = 15;
    int top_k = 5;
    float top_p = 0.95f;
    float temperature = 1.5f;
    float repetition_penalty = 3.0f;
    std::uint64_t seed = 42;
    // Grammar::enable_full_hands(); only for classes with a parts table (decode_tokens fails otherwise).
    bool full_hands = false;
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(int step, int max_steps)> progress;
};

// Returns the full id sequence (bos, class, generated ..., eos).
bool decode_tokens(TokenDecoder& net, const DecodeOptions& o, std::vector<int>* ids, std::string* error);

// Default of the rigid head (RigOptions::rigid_head) when a request does not set it: on for "vroid"
// (humanoid, the head joint is J_Bip_C_Head), off for "articulationxl" (any object: the heuristic head of a
// lamp, tree or crane would make its top stiff).
inline bool default_rigid_head(const std::string& cls) { return cls == "vroid"; }

// How the rigid head finds its region (RigOptions::rigid_head_mode, request option gufo.rigid_head_mode,
// environment GUFO_UNIRIG_RIGID_HEAD_MODE): "height" or "connected". Inline: the provider checks requests with it.
inline bool rigid_head_mode_valid(const std::string& mode) { return mode == "height" || mode == "connected"; }
// Default "connected" for "vroid" (checked on the GPU on six figures, 2026-12-23), "height" otherwise.
inline const char* default_rigid_head_mode(const std::string& cls) { return cls == "vroid" ? "connected" : "height"; }
// Default of RigOptions::fix_head_joint (request option gufo.fix_head_joint, environment GUFO_UNIRIG_FIX_HEAD_JOINT):
// on for "vroid", the only class whose head joint is checked.
inline bool default_fix_head_joint(const std::string& cls) { return cls == "vroid"; }
// Default of RigOptions::fix_stray_bones (gufo.fix_stray_bones, GUFO_UNIRIG_FIX_STRAY_BONES): on for "vroid", the only
// class whose free bones are checked.
inline bool default_fix_stray_bones(const std::string& cls) { return cls == "vroid"; }

}  // namespace gufo::unirig

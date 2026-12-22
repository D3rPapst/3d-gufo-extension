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

// Incremental grammar state of tokenizer_part.next_posible_token, fed with bos, class token, ...
class Grammar {
public:
    void push(int token);
    // mask[v] = true when token v may come next
    void allowed(bool* mask) const;

private:
    enum State { kBos, kClsPartJoint, kPartJoint, kJoint2, kJoint3, kBranchPartJoint, kJoint } state_ = kBos;
};

struct Skeleton {
    std::vector<std::array<float, 3>> joints;   // normalised frame ([-1, 1], Blender Z up)
    std::vector<std::array<float, 3>> tails;
    std::vector<int> parents;                    // -1 = root
    std::vector<std::string> names;
    std::string cls;                             // "" = none
};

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
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(int step, int max_steps)> progress;
};

// Returns the full id sequence (bos, class, generated ..., eos).
bool decode_tokens(TokenDecoder& net, const DecodeOptions& o, std::vector<int>* ids, std::string* error);

// Default of the rigid head (RigOptions::rigid_head) when a request does not set it: on for "vroid"
// (humanoid, the head joint is J_Bip_C_Head), off for "articulationxl" (any object: the heuristic head of a
// lamp, tree or crane would make its top stiff).
inline bool default_rigid_head(const std::string& cls) { return cls == "vroid"; }

}  // namespace gufo::unirig

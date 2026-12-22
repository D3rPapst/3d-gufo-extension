# UniRig (automatic rigging)

Written with AI assistance (Claude Code), 2026-12-20.

Native C++/HIP port of [UniRig](https://github.com/VAST-AI-Research/UniRig) (commit 6793c66,
weights `VAST-AI/UniRig`: `skeleton/articulation-xl_quantization_256`, `skin/articulation-xl`).
A GLB goes in; the same GLB comes out with joint nodes, one skin per mesh node and
`JOINTS_0` / `WEIGHTS_0` (4 influences, normalised) on every primitive. Geometry, UVs, materials
and textures are copied unchanged.

## Request

Provider `unirig` (object_generation), model directory with `unirig_skeleton.safetensors` and
`unirig_skin.safetensors` from `tools/unirig/convert.py`:

    gufo serve object-generation --model <models>\VAST-AI\UniRig\gufo --max-request-bytes 134217728

- `POST /v1/3d/generations {"model":"unirig","seed":42,"gufo":{"mesh":"data:model/gltf-binary;base64,..."}}`
- with the host patch of the local fork: `POST /v1/3d/rig {"model":"unirig","mesh":"...","seed":42}`
- `gufo.skeleton_class`: `articulationxl` (default, any object, bones `bone_<i>`) or `vroid`
  (humanoid, VRoid bone names; the model may add hand bones).
- `gufo.rigid_head` (boolean): after the reskin, every vertex of the skull region (above the head joint, or above the
  neck when its strongest bone is the head) gets weight 1 on the head joint, so hair, ears and glasses follow the head
  rigidly; the worker log prints `unirig: rigid head: N vertices set to the head bone` and the telemetry `rig` has
  `rigid_head` (the value used) and `warnings`. Default **on for `vroid`** (head joint `J_Bip_C_Head`) and
  **off for `articulationxl`**: there the head is a guess (the highest leaf at depth >= 3 whose parent has one child and
  that lies above every other joint), which on a lamp, tree or crane would stiffen the top. Set it explicitly to override.
  This is an addition to the original (deliberate difference); `false` gives the raw network weights.
- `gufo.full_hands` (boolean, default `false`): only with `skeleton_class` `vroid`; any other class is rejected with
  400 on `gufo.full_hands`. The grammar then enforces the complete humanoid, see "Complete hands" below.

## Token sequence

`tokenizer_part` with 256 coordinate steps: `bos`, class token, then joints as three coordinate tokens (x, y, z). A
joint whose parent is not the joint written just before it starts with `branch` and the three coordinates of its
parent. Part tokens (`body`, `hand`, `spring`) stand in front of the first joint of a part; `eos` ends the sequence.

- `articulationxl`: `bos, articulationxl, spring, joints ..., eos`. The class has no parts table, so the whole skeleton
  is one `spring` part in depth-first order and the number of joints is free; bones are named `bone_<i>`. A humanoid
  shape (22 + 30 joints, five fingers) cannot be enforced here: nothing in the sequence says which joint is a wrist.
- `vroid` (and `mixamo`, which the weights were not trained for and the request check does not accept):
  `bos, vroid, body, 22 joints, hand, 30 joints, [spring, free joints ...], eos`. The joints of `body` and `hand` come
  in the fixed order of the parts table (`configs/skeleton/vroid.yaml`), not depth-first, and the bone names are that
  table handed out in sequence order. The training tokenizer writes a part token only when every bone of the part
  exists and its parents are already written, so `hand` always means all 30 finger joints: thumb, index, middle, ring,
  little of the left hand, then index, thumb, middle, ring, little of the right hand, three joints each. Every finger
  chain starts with `branch` + the coordinates of its wrist (`J_Bip_L_Hand` for the first five, `J_Bip_R_Hand` for the
  last five); inside the body there are four branches (both shoulders from the upper chest, both legs from the hips).

The grammar of the original (`next_posible_token`) only checks the shape of the sequence, not the counts: `eos` is
legal right after the body part (22 bones, no fingers), a hand part may hold any number of joints, and fingers may come
in the `spring` part, where they are named `bone_<i>`. The names do not follow the counts either: a hand part with 24
joints gets the first 24 names of the table, so every bone after the missing chain has the wrong name (a right-hand
chain is called `J_Bip_L_Little*`). It also masks `branch` directly after a part token, although the tokenizer writes
exactly that in front of the first finger (`hand, branch, wrist, thumb`), so the sequence the network was trained on
for the hand part cannot be produced under the original mask.

The telemetry `rig` shows what a run produced: `joints`, `parts` (`[{"part":"body","joints":22},{"part":"hand",
"joints":30}]`, also `spring`; `none` for joints in front of any part token), `tree` (`leaves`, `max_children`,
`fans` = joints with three or more children, e.g. a wrist with four or five finger chains) and `warnings`
(`hand part has 24 of 30 joints; bone names after the gap are shifted`, `no hand part in the sequence; ...`).

## Complete hands (`gufo.full_hands`)

An addition to the original (deliberate difference). With `full_hands` the grammar follows the sequence of a complete
`vroid` humanoid instead of the free shape:

- after the class token only `body`; after exactly 22 body joints only `hand`; `eos` or `spring` only after exactly 30
  hand joints. After `spring` the original free grammar applies (without further part tokens), so hair or accessory
  bones stay possible and are named `bone_<i>` from 52 on.
- inside `body` and `hand` the tree is fixed: `branch` exactly in front of the joints whose parent in the table is not
  the previous joint (4 in the body, 10 in the hands: one per finger chain of three), nowhere else, and the three
  parent coordinates after a `branch` are forced to the tokens of that parent joint. Each beam has its own grammar
  state (joint counter and the body joints it has written).
- `branch` is allowed directly after `hand` and `spring`, unlike the original mask (see above).

Limits: the option enforces the number of joints, the tree and the names, not the positions. Where the 30 finger
joints lie is still the network's choice; on a figure with short, thick fingers a chain can end up inside a
neighbouring finger or in the palm. Only a GPU run on the figure shows whether the fifth finger sits where it should.
The decoder sees a mask it was not sampled with in the original pipeline, so results with the option differ from
runs without it for the same seed even on figures that already gave 52 bones. Without the option the decoding is
unchanged.

## Stages

| Stage | Where | Notes |
|---|---|---|
| GLB read, glTF Y up -> Blender Z up, exact weld, [-1, 1] box, angle-weighted normals | CPU | |
| SamplerMix 65 536 (8 192 vertices + area-squared surface samples) | CPU | own RNG |
| Michelangelo encoder (fixed `default_rng(0)` subset of 4 096, FPS -> 1 024 queries, 1 cross + 16 self blocks) | HIP | rocBLAS F32 |
| OPT-350m decoder, 24 layers, vocabulary 267, grammar mask | HIP + CPU | KV cache shared by the beams (token tree, index lists) |
| HF beam sampling (15 beams, top-k 5, top-p 0.95, T 1.5, repetition penalty 3 on log-softmax) | CPU | multinomial without replacement as top-k of p / Exp(1) |
| voxel skin prior: 196^3 inside cells (own rasteriser, 2 of 3 axes), graph, Dijkstra per joint | CPU | OpenMP |
| PTv3Object: SubMConv3d k5 stem + 31 blocks (SubMConv3d k3 CPE, serialised 1024-point patch attention, QK norm) | HIP | gather + GEMM, z / z-trans / hilbert / hilbert-trans fixed |
| bone encoder, 16 mesh-bone cross-attention blocks, per-(point, bone) MLP, voxel mask ^3 | HIP | |
| reskin (median of 7 nearest samples, one diffusion step, threshold 0.03), top 4 | CPU | numpy's buffered `+=` reproduced |

Deliberate differences to the original pipeline: no `fast_simplification` to 50 000 faces (samples
come from the full mesh), voxelisation by a rasteriser instead of pyrender, FP32 instead of the
bf16 autocast, own random numbers, PTv3 orders fixed (the original shuffles them with `randperm`),
stable sort of the serialisation codes, optional rigid head (`gufo.rigid_head`, above), optional grammar of the
complete humanoid (`gufo.full_hands`, above).

## Checks (gfx1151, Lars 99 824 vertices, `unirig_gpu_test parity`)

Against the original code on the CPU (`tools/unirig/ref/run_ref.py`, shims for spconv, flash-attn,
torch_cluster, torch_scatter, pyrender):

| Stage | rel. L2 | max abs |
|---|---|---|
| Michelangelo condition | 1.5e-6 | 1.3e-4 |
| OPT logits (teacher forcing, 112 positions) | 7.4e-7 | 2.9e-5 (argmax 112 / 112) |
| greedy decoding | identical sequence (114 tokens) | |
| voxel cells / voxel skin | 478 201 = reference / 1.8e-7 | 9.5e-7 |
| PTv3 features (reference with stable sort) | 2.8e-5 | 0.020 (max 251) |
| skin weights on the samples | 9.9e-6 | 1.4e-4 |
| reskin | 4.4e-8 | 3e-7 |

With pointcept's unstable `torch.argsort` the PTv3 features differ by 0.4 % (rel. L2) around
duplicate cells at patch borders; the original on CUDA is not deterministic there either.

Tests: `gufo3d_unirig_cpu_test` (serialisation codes against pointcept, grammar against the original state machine,
`full_hands` grammar and beam decoding on a decoder without a network, detokenise with part counts and warnings, FPS,
voxelisation, voxel skin, GLB round trip), `gufo3d_unirig_gpu_test parity|rig`.

# UniRig (automatic rigging) - internal port

Written with AI assistance (Claude Code), 2026-12-20. Internal use only, not published.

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
stable sort of the serialisation codes, optional rigid head (`gufo.rigid_head`, above).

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

Tests: `gufo3d_unirig_cpu_test` (serialisation codes against pointcept, grammar, detokenise, FPS,
voxelisation, voxel skin, GLB round trip), `gufo3d_unirig_gpu_test parity|rig`.

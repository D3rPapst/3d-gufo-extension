# Direct3D-V3 1.1 (mesh refiner)

Direct3D-V3 (DreamTechAI/Direct3D-V3, weights wushuang98/Direct3D-V3-1.1, MIT) turns an image and
a coarse mesh aligned with it into a fine mesh (shape only, no colour). It is a cascade of
latent-free sparse transformers: every token is one 8^3 patch of the signed distance field on
the surface band of the previous mesh, at 512, 1024 and (optionally) 1536 samples per axis.
`gufo serve object-generation --model <Direct3D-V3-1.1 snapshot>` serves it as model
`direct3d-v3` (provider `direct3d`).

Written with AI assistance (Claude Code).

## Differences to the original pipeline

| Original (`infer.py`) | Here |
| --- | --- |
| coarse mesh from VecShape (wushuang98/VecShape) | not ported: the request brings the coarse mesh (`gufo.mesh`), for example a `hunyuan3d-2.1` result of the same image |
| reference image: a normal map made by Qwen-Image-2.1-Turbo (Qwen Research License) | not used (licence): the RGBA image itself, as the original's `--no-enhance` / `--coarse-mesh` path |
| background removal with BiRefNet | not ported: the image must already carry alpha (no alpha counts as all foreground, like the original) |
| noise from a CUDA generator | torch's CPU generator (bit-identical to `torch.randn(..., generator=torch.Generator("cpu").manual_seed(seed))`), so a seed gives another sample than the CUDA reference |
| simplification with pyfqmr (4 M faces) | gufo's quadric decimation (`trellis2::decimate_mesh`), same target |
| result in the unit cube | scaled uniformly into the coarse mesh's bounding box (so it replaces the coarse mesh in place) |

The coarse mesh must use the frame of the image: Y up, front towards +Z, as glTF and Hunyuan3D-2.1
write it.

## Pipeline

1. Image: crop to alpha > 0, composite on grey 127, channels reversed to BGR (kept from the
   original), pad white to a square, PIL bilinear to 1536 px; per stage torch bicubic (antialias)
   to the stage's image size and ImageNet normalisation.
2. DINOv3 ViT-H+/16 (facebook/dinov3-vith16plus-pretrain-lvd1689m): outputs of blocks 4, 8, 16, 32,
   each through the final LayerNorm, concatenated -> [T, 5120] (T = 1029 at 512, 4101 at 1024).
3. Per stage: fit the mesh (longest side 1.9, then x 0.5) and voxelise its surface; every
   touched voxel and its +1 neighbours mark 8^3 patches; while there are more than `max_tokens`
   patches the mesh shrinks by 1 % per step.
4. Sampling (x0 prediction, 15 steps): `x = randn`, `t_i = linspace(0, 1, 16)`; each step
   predicts x0 (CFG 4 against the zero condition while 0.1 < t < 0.9), clamps to [-1, 1] and
   re-noises to `x0 t_{i+1} + (1 - t_{i+1}) randn`.
5. Sparse marching cubes on the sampled patches (level 0.1 at 512, 0 above), hole filling (ear
   clipping, edges up to 0.30 of the unit cube); the mesh is the input of the next stage.
6. Simplify to `max_faces` (default 4 M), turn the winding outward, fit into the input box.

## Building blocks

| Part | Files | Taken from | New |
| --- | --- | --- | --- |
| Weights | `dit.hip`, `dino.hip` | `gufo3d::TensorFile` (FP32 file -> F16 / F32 on the GPU), matrices transposed on load | official safetensors read directly; q / k / v and DINOv3's gate / up fused |
| DINOv3 ViT-H+ | `dino.hpp`, `dino.hip` | TRELLIS.2's ViT-L port (`trellis2::dinov3_patch_rows`, `dinov3_rope_angles`: head 64, theta 100) | width 1280, 20 heads, 32 layers, SwiGLU MLP, four block outputs through the final norm |
| SparseDiT | `dit.hpp`, `dit.hip` | Hi3D's HIP blocks (`hi3d/hip_ops`: F16 GEMMs via rocBLAS / hipBLASLt, LayerNorm, AdaLN, fused WMMA attention for head 96) | split-window attention (heads 0-7 in the regular windows, 8-15 in the shifted ones; tokens gathered per window), interleaved 3-axis RoPE before the per-head RMS norms, U-Net style skips (block 12 takes block 10 ... block 21 takes block 1), cross-attention K / V cached per stage, zero condition = `out_proj.bias` |
| Pixel-attention decoder | `dit.hip`, `ops.hip` | - | per-voxel 4-channel features modulated by the token (1536 -> 12 288 in chunks of 8192 tokens), compact window attention, per-voxel GELU MLP, fused kernels |
| Geometry | `geometry.cpp` | the voxel kernel's separating-axis test, the classic marching-cubes table (same rows as TripoSG's) | patch voxelisation, window partitions, sparse marching cubes, hole filling with the edge limit, faster `max_tokens` fit (jump to the predicted shrink step, then walk to the first fitting one) |
| Image | `preprocess.cpp` | PIL fixed-point resampling of `trellis2/preprocess` | bilinear filter, torch's antialiased bicubic |
| Cascade, runner | `pipeline.cpp`, `runner.cpp` | Hi3D's runner pattern, `trellis2::decimate_mesh`, GLB writer | DINOv3 loaded per job, one stage transformer at a time on the GPU |

## API

`POST /v1/3d/generations` with `model: "direct3d-v3"`:

| Field | Meaning |
| --- | --- |
| `image` | RGBA cutout of the object (the same view the coarse mesh was made from) |
| `gufo.mesh` | required: the aligned coarse mesh, base64 GLB or data URL |
| `gufo.resolution` | last stage: 512, 1024 (default) or 1536 (when `shape_transformers_1536` is installed) |
| `steps`, `guidance`, `seed` | 15 per stage, 4, default 42 |
| `gufo.max_tokens` | most patches per stage, 1..180 000 (default 180 000) |
| `gufo.max_faces` | simplification target, 0 or 10 000..5 000 000 (default 4 000 000) |
| `gufo.print_ready` ... | as for the other models |

The image encoder is searched next to the snapshot (`<snapshot>/image_encoder`,
`<snapshot>/../dinov3-vith16plus-pretrain-lvd1689m`, `<snapshot>/../../facebook/dinov3-...`) or
given with `--direct3d-image-encoder`. It is gated on Hugging Face (accept Meta's DINOv3 terms).

## Tests

- `gufo3d_direct3d_v3_cpu_test` (no weights, `ctest -L gufo3d`): stage configs, linspace / BF16
  time, window partitions, RoPE table, patch voxelisation and the `max_tokens` fit, sparse marching
  cubes on an analytic sphere (closed, volume within 2 %), hole filling and its edge limit, image
  preparation, the cascade with a fake backend (27 model calls per stage, BF16 time, result in
  the input box).
- `gufo3d_direct3d_v3_gpu_test` (built on request, run in a GPU pause): `dino` and `forward`
  against dumps of the PyTorch probe (`tools/direct3d_v3/referenz/run_probe.py`, FP32 on the GPU),
  `run` (a whole cascade with timings and peak GPU memory).

## Measurements

GPU: AMD Strix Halo (gfx1151, 64 GB unified, 48 GB for the GPU), Windows 11, TheRock ROCm 10.0,
13 Dec 2026. Test subject: the clay render of a full-body figure (`ton-wahl-rgba.png`, 1024 x 1536)
with its Hunyuan3D-2.1 mesh (gufo3d, seed 42, 622 682 faces) as the coarse mesh, seed 2026.

Parity against the PyTorch probe (FP32 on the GPU, the original code with SDPA instead of
flash-attn):

| Check | Result |
| --- | --- |
| DINOv3 ViT-H+ features at 512 (1029 x 5120) | rel. L2 3.5e-6 (FP32 weights) |
| one transformer call, 1500 tokens, t = 0.2, with and without the image condition | time embedding, embedder, blocks 0 / 11 / 21, decoder input, decoder block 0 and the x0 output: rel. L2 at most 0.2 % (block 11), x0 output 0.1 % (largest absolute difference 0.006 in [-1, 1]) |
| whole 512 stage (same CPU-generator noise, FP32 time) | 574 536 faces against 574 508, Chamfer 0.096 % of the bounding-box diagonal, F-score@0.005 = 1.0 |

Native runs (`gufo3d_direct3d_v3_gpu_test run`, defaults: 15 steps, CFG 4, max_tokens 180 000):

| Last stage | Tokens per stage | Sampling per stage | Total | GPU peak | Faces |
| --- | --- | --- | --- | --- | --- |
| 512 | 4 791 | 25 s | 60 s | 10.3 GB | 574 536, closed |
| 1024 | 4 791 / 19 419 | 25 s / 114 s | 222 s | 13.4 GB | 2 300 828, closed |
| 1536 | 4 791 / 19 419 / 44 661 | 25 s / 114 s / 314 s | 590 s | 18.3 GB | 5 205 754 -> 4 000 000, closed |

Each stage also loads its transformer (28 s from disk, FP32 -> F16) and runs DINOv3 (5-16 s
including its load); 27 transformer calls per stage (12 of the 15 steps with CFG). The PyTorch
probe needed 92 s for the 512 stage in FP32. The original code in BF16 (PyTorch 2.13 ROCm on the same GPU,
AOTriton SDPA) up to 1024: 194 s in total (sampling 28 s + 119 s, GPU peak 8.2 GB, 2 293 392 faces,
closed); the native sampling is as fast (25 s + 114 s), the native total is higher because each
stage converts the FP32 checkpoint to F16 on load (28-35 s); the higher GPU peak comes from the F32
activations.

Quality (white-clay renders of the same figure against Hunyuan3D-2.1 alone, Hi3D 1024 on the same
coarse mesh and an earlier TRELLIS.2 1536 run of the same figure): the cleanest face and hair of
the four, smooth cloth, one closed body (Hi3D 1024: 34 parts, not closed; TRELLIS.2 1536: 35 719
parts). The back of the head stays as bald as in the coarse mesh: the model follows the coarse
mesh where the single front image says nothing. The native 1024 result and the PyTorch 1024 result
look the same apart from the different noise (CUDA against CPU generator).

Not measured: other subjects, a real normal-map reference image, the 1536 stage of the original
code (the PyTorch probe does not fit the 15.6 GB host RAM of this machine at 1536 together with
the production pause guard).

Provider route (`gufo serve object-generation`, gfx1151, 2026-12-14): a request without `gufo.mesh`
and one with `gufo.resolution` 768 are refused with 400 before the job starts; a 1024 job with the
same image, coarse mesh and seed took 223 s and gave the same shape as the GPU test program
(F-score@0.005 1.0, Chamfer 0.107 % of the diagonal, 2 304 518 against 2 300 828 faces).

## Licence

Direct3D-V3 code and weights: MIT (`licenses/direct3d-v3.txt`). DINOv3 weights: DINOv3 License
(`licenses/dinov3.txt`, "Built with DINOv3"). The weights are not mirrored.

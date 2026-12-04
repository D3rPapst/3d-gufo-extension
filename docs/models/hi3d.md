# Hi3D v1.0 (mesh refiner)

Hi3D v1.0 (hi3d-official/Hi3Dv1.0, formerly SPARC3D) turns a coarse mesh and an image of the
same object into a fine, closed mesh (shape only, no colour). `gufo serve objekt --hi3d DIR`
serves it as model `hi3d`. The CPU FP32 reference of every building block is checked against
the PyTorch probe; the GPU path (HIP + rocBLAS / hipBLASLt) is verified on the GPU since
gufo-studio-windows 2.2.22 (test figure H-ton at 1024: 184 s, Chamfer distance 0.13 % of the
bounding-box diagonal against PyTorch, 3 Dec 2026).

Written with AI assistance (Claude Code).

## Pipeline

1. Voxelise the coarse mesh at its surface (64^3, at most 80 000 voxels; otherwise the grid
   shrinks in 5 % steps).
2. Image: DINOv2-L at 756 px (2917 tokens) and CLIP-L/14 at 224 px (the pooled vector is
   appended to every token) -> condition [2917, 2048].
3. Flow transformer (`transformer_512`, from pass 2 on `transformer_1024`): Heun, 25 steps,
   schedule by voxel count ("token warp"), guidance against the null condition
   (4 / 10 t^2 / off below t = 0.7).
4. PTv3 decoder: latent 64^3 -> points 512^3 with sign, SDF and displacement per corner.
5. FlexiCubes -> triangles; holes closed by ear clipping.
6. For 1024 / 1536: voxelise the mesh again (128^3 / 192^3) and repeat from step 3.
7. Drop small pieces, simplify to 1 M faces (2 M at 1536).

## Building blocks and TRELLIS.2

| Part | Files | Taken from TRELLIS.2 / gufo | New |
|---|---|---|---|
| Weight loading | `dit_cpu.cpp`, `decoder_cpu.cpp` | `gufo3d::TensorFile` (F16 -> F32) | no converter: the official safetensors are read directly; the spconv kernel `[Co,3,3,3,Ci]` = `[Co, 27*Ci]` in TRELLIS.2 tap order; matrices transposed on load |
| Sparse convolution, voxel hash, neighbour table | `ops_cpu.cpp` | `trellis2/sparse_conv` (hash, `[N,27]` table) | convolution without im2col (tap by tap, axpy) |
| Flow transformer | `dit.hpp`, `dit_cpu.cpp` | layout of `trellis2/dit` (shared AdaLN + per-block vector, cross-attention, GELU-tanh MLP), time sinusoids | width 2112, 22 x 96, 24 blocks; RoPE **before** RMS norm, 16 frequencies per axis, adjusted from coordinate 64; cross-attention without qk norm; IO ResBlocks with down/upsampling and skips (mean including the zero row, like `scatter_reduce`) |
| Sampler | `scheduler.hpp` | formulas as in `trellis2/scheduler.hpp` | Heun 2nd order, token warp, gamma boost, guidance curve, `torch.randn` (mt19937 + Box-Muller) for the same start noise |
| PTv3 decoder | `decoder.hpp`, `decoder_cpu.cpp` | sparse convolution, LayerNorm | GroupNorm on points, Z curve / transposed Z curve, window attention 48 x (32 x 16) with a shifted last window, cpe, unpooling with a child classifier (x = high bit) |
| FlexiCubes, holes | `mesh_extract.cpp`, `flexicubes_tables.inc` | `trellis2::Mesh`, `mesh_stats` | FlexiCubes (NVIDIA, Apache-2.0) with a thin ambiguity resolution, ear clipping like `fill_hole.py` |
| Voxelisation | `voxelize.cpp` | - | triangle-box test like the Triton kernel, z-major order, budget loop |
| Image encoder | `encoder.hpp`, `encoder_cpu.cpp`, `encoder_hip.hip` | layout like `triposg/dinov2`, PIL LANCZOS from `trellis2/preprocess` | own ViT for the HF names: DINOv2-L at 756 px (position table 37^2 -> 54^2 bicubic like transformers 4.46), CLIP-L/14 pooler, image frame like `prepare_image` (PIL rounding), L2 norm, [2917, 2048] |
| Pipeline, post-processing | `pipeline.hpp`, `pipeline.cpp` | `trellis2/mesh_post` (pieces < 0.5 % dropped, simplification), `read_glb` / `write_glb`, preview | ladder 64^3 -> 128^3 -> 192^3, one CPU random generator across all passes, centre / radius 1 like the original, then scaled uniformly into the box of the input mesh |
| GPU path | `hip_ops.hip`, `dit_hip.hip`, `decoder_hip.hip`, `encoder_hip.hip` | pattern of `trellis2/ss_dec.hip` (HIP + rocBLAS, without the Qwen-Image runtime), TRELLIS.2 neighbour table (host) | GEMM with F16 weights x F32 (DiT, as stored) or F32 (decoder, encoder); DiT attention (head 96) as a fused WMMA kernel in F16 (online softmax, no score buffer, after gufo's Wan 2.2 attention kernel; `HI3D_ATTN=gemm` = GEMM path); otherwise dense attention (encoder) as rocBLAS GEMM over the heads + row softmax in query blocks (<= 256 MiB of scores; DiT F16 like flash-attn, encoder F32); decoder windows (head 16) through index arrays in the tile kernel; scratch allocator instead of hipMalloc/hipFree per block; F16 GEMMs pick rocBLAS or hipBLASLt with F32 or F16 result per shape by a one-off timing (`HI3D_GEMM=rocblas` = old path); `hi3d_gpu_test profile` prints the time per part; K/V of the image condition cached per block; null condition exactly as `to_out(v_bias)` |
| Runner | `runner.hpp`, `runner.cpp`, `runner_stub.cpp` (host: `media_serve.cpp`, `objekt_service.cpp`) | `ObjektRunner`, jobs, GLB, print step | `--hi3d DIR`; encoder loaded only for encoding, `transformer_512` freed before `_1024`, decoder stays |

## API

`POST /v1/3d/generations` with `model: "hi3d"`:

| Field | Meaning |
|---|---|
| `mesh` | coarse mesh as base64 GLB or data URL, **or** |
| `source_job` | id of a finished job of the same worker (for example TRELLIS.2) whose `model.glb` is used |
| `image` | image of the same object (PNG with alpha) |
| `resolution` | 512, 1024 (default), 1536 |
| `steps`, `seed` | 25 / 42 |
| `max_faces`, `preview`, `print_ready` ... | as for [TRELLIS.2](trellis2.md) |

Without a mesh, or with both fields: 400 `missing_mesh`; an unknown or unfinished job:
400 `invalid_source_job`.

In a router, Hi3D runs as its own worker (for example `[external/hi3d]` with
`args = serve objekt` and `hi3d = DIR`). Because Hunyuan3D-2.1 and Hi3D are separate workers, a
client that refines a Hunyuan3D result sends the coarse mesh as `mesh` (GLB as a data URL)
together with the same image; `source_job` only works inside one worker.

`progress` in the job is the share of the whole job (`progress.hpp`: estimated seconds per
stage, adjusted to the voxel count of each pass; long steps such as loading a transformer keep
advancing on a timer), `phase` only the label (`encode`, `load 2/2`, `denoise 2/2`,
`decode 2/2`, `mesh 2/2`, `postprocess`, `export`). Up to 2.2.22 the value jumped to 99 % after
the first pass (about 1 min) at 1024.

## Tests

- `gufo3d_hi3d_cpu_test` (no weights, `ctest -L gufo3d`): GEMM, convolution against a dense
  reference, downsampling, Z curve, window attention, schedule, `torch.randn`, RoPE, a small
  random DiT, FlexiCubes + holes on a sphere, voxelisation, progress plan.
- `gufo3d_hi3d_dump_test` (built on request; `HI3D_DUMP_DIR`, `HI3D_WEIGHTS_DIR`,
  `HI3D_IMAGE_RGBA`; stages `mod input block0 decoder encoder mesh`) compares against dumps of
  the PyTorch probe (test figure P1 -> 1024, seed 42). The probe runs the DiT in FP16, this
  reference in FP32.
- `gufo3d_hi3d_gpu_test` (built on request, HIP, run in a GPU pause): stages `encoder
  encoder_cpu dit call0 decoder`, `profile`, and `refine` (a whole run, compared with a
  previous GLB).

Measured on 29 Nov 2026 (CPU, 4 threads, pass 1, 3230 voxels -> 718 coarse tokens):

| Stage | Result |
|---|---|
| `mod` (time embedding + AdaLN, t = 1040) | rel. L2 error 2.0e-4 |
| `input` (`torch.randn` seed 42 -> IO path up to block 0) | same 718 coordinates in the same order, rel. L2 8.4e-4 (7 s) |
| `block0` (one transformer block) | rel. L2 4.8e-4, change made by the block 5.3e-4 (7 s) |
| `decoder` (latent 64^3 -> 512^3) | 295 770 instead of 295 784 points, Jaccard 0.99966; attributes rel. L2 1.8 %, sign logits 2.0 %, corner signs 99.98 % equal (the rest: autocast FP16 in the original); 188 s, 0.95 GB RAM |
| `encoder` (test image -> frame -> DINOv2 756 + CLIP-L, 3 Dec) | DINOv2 tokens rel. L2 1.0e-5, CLIP pooler 8e-6 (95 s, 8 threads). Before: 3.8e-2, with the position table scaled by `scale_factor (54 + 0.1) / 37` instead of `size = 54` as in transformers 4.46 |
| `mesh` (decoder dump -> FlexiCubes -> holes -> 128^3) | 581 086 faces, 2247 holes closed, 0 open edges; voxels for pass 2 **identical** to the probe (16 879, same order), 2.5 s |

GPU (gufo3d extension build, 4 Dec 2026, `refine` H-ton -> 1024, seed 42, 192 s): 999 976 faces,
closed; Chamfer 0.13 % of the diagonal against the gufo-studio-windows build (999 956 faces) and
0.12 % against PyTorch, F-score@0.005 above 0.9998 in both cases. The run is not bit-identical
to the in-tree build; the cause is not analysed yet (one candidate: the GEMM path is picked by
timing per shape, see above).

Not yet checked against dumps: all 24 blocks and the output path (`out_blocks`), a whole
sampler run on the CPU (too slow there: about 65 transformer calls per pass).

## Licence

Hi3D Open License Agreement 1.0 (`licenses/hi3d.txt`): private and commercial use allowed.
When you pass on code or weights, include the licence and the notice
(`licenses/hi3d-notice.txt`, `licenses/hi3d-third-party.txt`) and name "Powered by Hi3D 1.0" in
a product. FlexiCubes: Apache-2.0 (`licenses/flexicubes.txt`). DINOv2 (Apache-2.0) and CLIP (MIT)
weights come with the Hi3D download. The weights are not mirrored.

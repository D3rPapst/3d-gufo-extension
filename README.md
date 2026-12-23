# 3d-gufo-extension

Image to 3D for [Gufo](https://github.com/gufo-org/gufo): native C++/HIP ports of
TripoSG, TRELLIS.2, Hunyuan3D-2.1 (shape and paint), Hunyuan3D-2mv, the Hi3D and Direct3D-V3 mesh
refiners and UniRig rigging, plus a print step that
turns any result into one watertight body (STL, or GLB with vertex colours) at a chosen
height in millimetres. No Python and no PyTorch at run time.

> Written with AI assistance (Claude Code). The code comes from the
> [gufo-studio-windows](https://github.com/D3rPapst/gufo-studio-windows) fork, where it runs
> behind `gufo serve objekt`.

**Status: development, version 0.4.0 (December 2026).** The models are providers of Gufo's
experimental `object_generation` capability (`gufo serve object-generation`,
`POST /v1/3d/generations`), added upstream in gufo-org/gufo#1832. The CPU part (probes, request
checks, print step, result encoding) builds and its tests pass against upstream Gufo `main`. GPU
run through the new route (gfx1151, Windows, 2026-12-11): TripoSG, TRELLIS.2 (model and print GLB)
and Hunyuan3D-2.1 bit-identical to 0.1.0, Hi3D the same form (F-score@0.005 0.9998); TripoSG 93 s,
TRELLIS.2 at 512 33 s, Hunyuan3D-2.1 169 s, Hi3D at 1024 214 s.
0.3.0 adds the Direct3D-V3-1.1 mesh refiner (provider `direct3d`, model `direct3d-v3`): parity with
the original code checked on the GPU, 222 s up to 1024 and 590 s up to 1536 on gfx1151 (see
docs/models/direct3d-v3.md). Through the provider route (2026-12-14): request checks answer 400 for a
missing `gufo.mesh` and an unsupported resolution; a 1024 job took 223 s and gave the same shape as
the GPU test program (F-score@0.005 1.0, Chamfer 0.11 % of the diagonal, 2 304 518 / 2 300 828 faces).

0.4.0 (2026-12-22, shipped as `gufo-3d.exe` of gufo-studio-windows 2.2.32) repairs the meshes and adds
three providers. Measured on gfx1151 under Windows:

- **TripoSG:** resolution 1024 is the default (256, 512, 1536 and 2048 on request; blockwise
  refinement above 512). From 1024 on a local surface level (+0.45 on small flat plateaus) closes
  thin shells; a guard keeps small compact blobs apart from the body, and loose parts below 0.5 %
  of the largest part's faces are removed. Test figure at 1024: 1 connected part instead of 31
  without the removal. 512: 118 s, 1024: 299 to 307 s, 1536: 677 s; 6.8 to 7.8 GB of GPU memory.
  The band and the marching cubes (Lewiner) follow the original; the local level does not
  (`GUFO_TRIPOSG_ISO_LOCAL=0` switches it off). See docs/models/triposg.md.
- **TRELLIS.2:** narrow-band remesh before decimation as in the reference export, texture sampled
  on the raw decoder surface with the whole atlas filled, normals joined across UV seams,
  decimation with edge-length and skinny-triangle costs, request option `metallic_scale`. At 1024
  with texture: 500,000 faces, 0 open and 0 non-manifold edges.
- **Hunyuan3D-2mv** (provider `hunyuan3d_mv`): one to four named views to a closed mesh; three
  views at 512 with 50 steps take 186 s and 8.3 GB. The turbo variant has only been run in the
  CPU checks.
- **Hunyuan3D-2.1 Paint** (provider `hy3dpaint`): texels no view sees are filled from the
  neighbouring mesh surface instead of the UV neighbourhood (CPU test: 1,821 of 2,601 unseen
  texels took their colour from another UV island before, none now). `gufo.views` is an upper
  limit. 185 to 222 s, 16.6 to 17.2 GB.
- **UniRig** (provider `unirig`): `rigid_head` is off by default for `articulationxl` and on for
  `vroid`; the worker log and the job telemetry say what the pipeline did.
- Hunyuan3D-2.1 and 2mv use Lewiner marching cubes and remove enclosed parts before decimation;
  the input images of all models lose small detached alpha islands before cropping; geometry
  log lines for TripoSG and Hunyuan3D.

| Item | Value |
| --- | --- |
| Registry name | `gufo3d`: providers `triposg`, `trellis2`, `hunyuan3d`, `hunyuan3d_mv`, `hi3d`, `direct3d`, `unirig`, `hy3dpaint` (capability `object_generation`, experimental) |
| Maintainer | [@D3rPapst](https://github.com/D3rPapst) |
| Extension API | `>= 0.3.82` (the experimental media capabilities of gufo-org/gufo#1832) |
| Platforms | windows (AMD Strix Halo, `gfx1151`); Linux untested, not claimed |
| Weights | converted safetensors, not bundled (see [Models](#models)) |
| License | MIT (this code); model code and weights under their own licences, see NOTICE |

## Serve

One server runs one model. Gufo picks the provider whose probe claims `--model`:

```powershell
gufo serve object-generation --model <models>\triposg\triposg.safetensors
gufo serve object-generation --model <models>\trellis2 --trellis2-texture
gufo serve object-generation --model <models>\hunyuan3d-2.1-shape.safetensors
gufo serve object-generation --model <models>\hunyuan3d-2mv-turbo.safetensors --max-request-bytes 134217728
gufo serve object-generation --model <models>\Hi3Dv1.0 --max-request-bytes 134217728
gufo serve object-generation --model <models>\Direct3D-V3-1.1 --max-request-bytes 134217728
```

`POST /v1/3d/generations` runs a job (`GET .../{id}` for status and progress,
`GET .../{id}/content` for the result, `Prefer: wait` to hold the request until it ends):

```json
{"model": "trellis2", "image": "data:image/png;base64,...", "seed": 42, "steps": 12,
 "response_format": "glb",
 "gufo": {"resolution": 1024, "view_2": "data:image/png;base64,...", "print_ready": true,
          "print_eye_height_mm": 28}}
```

| Field | Models | Meaning |
| --- | --- | --- |
| `image` | all, required | PNG with alpha (the object cut out), or JPEG/WebP |
| `seed`, `steps` | all | sampler seed (default 42) and steps (TripoSG and Hunyuan3D 50, TRELLIS.2 12, Hi3D 25, Direct3D-V3 15 per stage; at most 200) |
| `guidance` | triposg, hunyuan3d, hunyuan3d-2mv, direct3d-v3 | CFG scale (default 7 / 5 / 5 / 4, 0..30); hunyuan3d-2mv-turbo: the guidance input of the distilled DiT (default 5, no CFG) |
| `response_format` | all | `glb` (default) or `stl` (the print step's binary STL, millimetres, Z up) |
| `gufo.resolution` | all | TripoSG 256 / 512 / 1024 (default) / 1536 / 2048, Hunyuan3D 256 / 384 / 512, TRELLIS.2 512 / 1024 / 1536, Hi3D and Direct3D-V3 512 / 1024 / 1536 |
| `gufo.max_faces` | all | decimate to at most this many faces (default 200 000, Direct3D-V3 4 000 000; 0 keeps all) |
| `gufo.max_tokens` | direct3d-v3 | most 8^3 SDF patches per stage (1..180 000, default 180 000) |
| `gufo.image_size`, `gufo.num_tokens` | triposg | experimental: DINOv2 input 224 (default) or another multiple of 14 up to 518 (238 … 518) and latent tokens 2048 (default) / 4096; sizes the model was not trained with, see [triposg](docs/models/triposg.md#input-size-experimental) |
| `gufo.view_2` .. `gufo.view_4` | trellis2, hunyuan3d-2mv | further views of the same object (base64 or data URL); for hunyuan3d-2mv they mean left, back, right |
| `gufo.image_view` | hunyuan3d-2mv | which view `image` shows: `front` (default), `left`, `back`, `right` |
| `gufo.view_front` / `view_left` / `view_back` / `view_right` | hunyuan3d-2mv | a further view from that side (1..4 views in all, each side once) |
| `gufo.multi_mode` | trellis2 | `stochastic` (default) or `multidiffusion` for several views |
| `gufo.texture`, `gufo.texture_size` | trellis2 | texture flow (server started with `--trellis2-texture`); 0 = vertex colours, else baked PBR textures |
| `gufo.mesh` | hi3d, direct3d-v3, required | the coarse mesh to refine: base64 GLB or data URL (for example a `hunyuan3d` result) |
| `gufo.print_ready` | all | return the print GLB (one watertight body, millimetres) instead of the model's mesh |
| `gufo.print_height_mm` / `gufo.print_eye_height_mm` | all | print size: total height, or sole-to-eye height (default 28 mm); `gufo.print_eye_ratio` 0.5..1 |

`GET /v1/models` lists the fields and options each model accepts; any other field returns 400
before a job is queued. The job's `gufo.telemetry` carries the mesh statistics, timings, the
print check (`watertight`, size in mm) and the attribution text the model licences ask for.

Hi3D and Direct3D-V3 refine a mesh another model made. Run `hunyuan3d` (or `trellis2`) first, then
send its GLB as `gufo.mesh` together with the same image to a `hi3d` or `direct3d-v3` server.

### What the experimental contract does not cover yet

- **One result file per job.** The fork's service returned the model GLB, a preview PNG, `print.stl`
  and `print.glb` from one job. Here a job returns one file: `response_format` and
  `gufo.print_ready` choose which, so the model GLB and the print files take separate jobs (and
  separate runs of the model). The preview PNG is not returned.
- **Extra images and meshes only as `gufo` strings.** `image` is the only media field. TRELLIS.2's
  further views and Hi3D's coarse mesh are base64 strings in `gufo` options (no multipart upload,
  no binary option type), so a 10 MB GLB travels as about 14 MB of JSON.
- **No chaining between jobs.** The fork took `source_job` (the GLB of a finished job) for Hi3D;
  the contract has `video_id` for videos but nothing for objects, and two models need two servers.
- **No attribution field.** Hunyuan3D-2.1, Hi3D and DINOv3 (TRELLIS.2) ask for notices; they are in
  the job telemetry, not in `GET /v1/models`.
- Progress is covered (`MediaProgress`); the runners report one share of the whole job, so
  `progress` rises steadily across phases.

## Models

| Model ID | What it does | Original | Licence | Converted weights |
| --- | --- | --- | --- | --- |
| `triposg` | image → shape (GLB) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT | [D3rPapst/triposg-gufo](https://huggingface.co/D3rPapst/triposg-gufo) (3.9 GB) |
| `trellis2` | image (1-4 views) → shape with vertex colours or PBR textures, 512 / 1024 / 1536 | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT | [D3rPapst/trellis2-gufo](https://huggingface.co/D3rPapst/trellis2-gufo) (9.8 GB) + DINOv3 (convert yourself) |
| `hunyuan3d-2.1` | image → closed coarse shape | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | Tencent Hunyuan 3D 2.1 Community License (**not valid in the EU, UK and South Korea**) | convert yourself, not published |
| `hunyuan3d-2mv`, `hunyuan3d-2mv-turbo` | 1-4 tagged views (front / left / back / right) → closed shape | [tencent/Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) | Tencent Hunyuan 3D 2.0 Community License (**not valid in the EU, UK and South Korea**) | convert yourself, not published |
| `hi3d` | coarse mesh + image → fine closed mesh (shape only) | [hi3d-official/Hi3Dv1.0](https://huggingface.co/hi3d-official/Hi3Dv1.0) | Hi3D Open License 1.0 ("Powered by Hi3D 1.0") | official safetensors, no conversion |
| `direct3d-v3` | aligned coarse mesh + image → fine mesh (shape only), 512 / 1024 / 1536 | [wushuang98/Direct3D-V3-1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1) | MIT; image encoder DINOv3 License | official safetensors, no conversion, + the gated DINOv3 ViT-H+/16 |
| `hunyuan3d-2.1-paint` | mesh (GLB) + 1-4 reference images → the same mesh with baseColor and metallicRoughness textures | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) (`hunyuan3d-paintpbr-v2-1`) | Tencent Hunyuan 3D 2.1 Community License (**not valid in the EU, UK and South Korea**) | convert yourself (`tools/hy3dpaint/convert.py`), not published |
| `unirig` | mesh (GLB) → the same mesh with skeleton and skin weights | [VAST-AI/UniRig](https://huggingface.co/VAST-AI/UniRig) | MIT | convert yourself (`tools/unirig/convert.py`) |

Converters use the Python standard library and numpy; nothing from a model folder is
executed.

```powershell
# TripoSG: download the converted file, or convert the snapshot yourself
hf download D3rPapst/triposg-gufo --local-dir <models>\triposg
python -I tools\triposg\convert_hf_to_gufo.py <TripoSG snapshot> <models>\triposg\triposg.safetensors

# TRELLIS.2: six converted parts, plus the gated DINOv3 encoder (accept Meta's terms first)
hf download D3rPapst/trellis2-gufo --local-dir <models>\trellis2
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir <dinov3 snapshot>
python -P -E tools\trellis2\convert_hf_to_gufo.py --dinov3 <dinov3 snapshot> --out <models>\trellis2 --parts dinov3
# optional 1024 / 1536 cascade
python -P -E tools\trellis2\convert_hf_to_gufo.py --trellis2 <TRELLIS.2-4B snapshot> --out <models>\trellis2 --parts shape_flow_1024,tex_flow_1024

# Hunyuan3D-2.1 shape (check the licence territory first)
python -I tools\hunyuan3d\convert_to_gufo.py <Hunyuan3D-2.1>\hunyuan3d-dit-v2-1\model.fp16.ckpt <models>\hunyuan3d-2.1-shape.safetensors

# Hunyuan3D-2mv (normal or turbo; the variant comes from the config.yaml beside the file; check the licence territory first)
python -I tools\hunyuan3d_mv\convert_to_gufo.py <Hunyuan3D-2mv>\hunyuan3d-dit-v2-mv\model.fp16.safetensors <models>\hunyuan3d-2mv.safetensors
python -I tools\hunyuan3d_mv\convert_to_gufo.py <Hunyuan3D-2mv>\hunyuan3d-dit-v2-mv-turbo\model.fp16.safetensors <models>\hunyuan3d-2mv-turbo.safetensors

# Hi3D: the official files are read directly
hf download hi3d-official/Hi3Dv1.0 --local-dir <models>\Hi3Dv1.0

# Direct3D-V3: official files (1536 optional) and the gated DINOv3 ViT-H+/16 beside them
hf download wushuang98/Direct3D-V3-1.1 --local-dir <models>\wushuang98\Direct3D-V3-1.1
hf download facebook/dinov3-vith16plus-pretrain-lvd1689m --local-dir <models>\facebook\dinov3-vith16plus-pretrain-lvd1689m
```

Per-model notes (architecture, measurements against the PyTorch references, limits):
[triposg](docs/models/triposg.md), [trellis2](docs/models/trellis2.md),
[hunyuan3d](docs/models/hunyuan3d.md), [hunyuan3d-2mv](docs/models/hunyuan3d-2mv.md), [hi3d](docs/models/hi3d.md), [direct3d-v3](docs/models/direct3d-v3.md).

## Print step

`src/core/mesh/print_ready.*` closes a mesh by voxels, runs marching cubes, snaps the result
back onto the original surface, smooths it (Taubin), keeps the vertex colours, scales it to a
total height (or a sole-to-eye height for figures) and writes a binary STL (Z up,
millimetres) and a print GLB. It is CPU only and has no dependencies.

## Build with Gufo

```powershell
# CPU (libraries, probes, request checks, print step, tests); the providers report themselves
# unavailable in this build
cmake --preset windows-cpu-test -DGUFO_EXTENSION_DIRS=D:/path/to/3d-gufo-extension
cmake --build --preset windows-cpu-test --target gufo3d_provider_object_runner_test --parallel 2
ctest --test-dir build/windows-cpu-test -L gufo3d --output-on-failure

# HIP (gfx1151): gufo.exe with the four providers, and the on-request GPU checks
cmake --preset windows-release -DBUILD_TESTING=ON -DGUFO_EXTENSION_DIRS=D:/path/to/3d-gufo-extension
cmake --build build/windows-release --target gufo gufo3d_hunyuan3d_gpu_test gufo3d_hi3d_gpu_test
```

Without zlib (upstream Gufo) the PNG textures are compressed by a small built-in deflate.

## Layout

| Path | Content |
| --- | --- |
| `src/models/triposg` | DINOv2-L, rectified-flow DiT, shape VAE, SDF grid, marching cubes, decimation, GLB |
| `src/models/trellis2` | sparse voxel engine, DINOv3, flow DiTs, sparse decoders, dual-grid mesh, texture baking (xatlas) |
| `src/models/hunyuan3d` | Hunyuan3D-2.1 preprocessing, sampler, hierarchical decoding, floater removal (on the TripoSG classes) |
| `src/models/hi3d` | Hi3D flow transformer, PTv3 decoder, FlexiCubes, voxelization, refinement ladder |
| `src/models/direct3d_v3` | Direct3D-V3 DINOv3 ViT-H+, sparse SDF transformer with pixel-attention decoder, patch voxelisation, sparse marching cubes, cascade |
| `src/models/gufo3d` | safetensors reader and the vendored Qwen-Image BF16 HIP runtime (`gufo3d_qi`) |
| `src/core/mesh` | print step |
| `tests/` | CPU tests (`ctest -L gufo3d`), PyTorch dump comparisons and GPU checks (built on request) |
| `tools/` | weight converters and reference scripts |
| `src/provider` | the `object_generation` providers: probes, request checks, print step, result |
| `host/` | how gufo-studio-windows served version 0.1.0 (library kind) |

## Status and gaps

- CPU: the model tests (25) and the provider tests (request checks, mapping, progress,
  cancellation, print step, probes) run without weights against upstream Gufo `main`.
- HIP (`gfx1151`, 4 Dec 2026, library build): Hunyuan3D-2.1 at 512, seed 42 gives a bit-identical
  mesh to the in-tree build of gufo-studio-windows (623 688 faces, 166 s). Hi3D refine to 1024
  gives the same form, not the same bits (Chamfer 0.13 % of the diagonal against the in-tree
  build, 0.12 % against PyTorch, 192 s).
- Not yet run: Linux,
  other GPUs, `gufo extension install` as a module.
- Version 0.1.0 was a `"kind": "library"` extension for hosts with their own 3D service
  (gufo-studio-windows `gufo serve objekt`, see [host/README.md](host/README.md)); Gufo builds
  before the experimental media capabilities cannot configure 0.2.0 or later.

## Licence

MIT for the code in this repository (see LICENSE). The ported model code follows the
licences listed in NOTICE, with the full texts in `licenses/`: TripoSG, TRELLIS.2, TRELLIS and Direct3D-V3
(MIT), DINOv3 (DINOv3 License), DINOv2 (Apache-2.0), CLIP (MIT), Hi3D (Hi3D Open License 1.0,
with its notice and third-party index), FlexiCubes (Apache-2.0), Hunyuan3D-2.1 (Tencent
Hunyuan 3D 2.1 Community License and Tencent's notice file, also for the paint model),
Hunyuan3D-2mv (Tencent Hunyuan 3D 2.0 Community License and Tencent's notice file), UniRig (MIT),
the ported OpenCV functions (Apache-2.0), the Lewiner marching cubes of scikit-image
(BSD-3-Clause) and xatlas (MIT). Model weights
are not included and keep their own licences.

The Hunyuan3D-2.1 and Hunyuan 3D 2.0 licences do not apply in the European Union, the United Kingdom and South
Korea, and its use restrictions (sections 5(a) and 5(b), Acceptable Use Policy) bind
everyone who uses the converted weights. Hi3D asks for "Powered by Hi3D 1.0" in products and
TRELLIS.2 for "Built with DINOv3"; the runners return these texts as `attribution()`, and the
providers put them into each job's telemetry.

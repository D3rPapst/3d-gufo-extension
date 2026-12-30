# 3d-gufo-extension

Image to 3D for [Gufo](https://github.com/gufo-org/gufo): native C++/HIP ports of
TripoSG, TRELLIS.2 and the Hi3D and Direct3D-V3 mesh refiners, plus a print step that
turns any result into one watertight body (STL, or GLB with vertex colours) at a chosen
height in millimetres. No Python and no PyTorch at run time.

> Written with AI assistance (Claude Code). The code comes from the
> [gufo-studio-windows](https://github.com/D3rPapst/gufo-studio-windows) fork, where it runs
> behind `gufo serve objekt`.

> **Licence in short.** The code is MIT, except `src/models/hi3d` (with `tools/hi3d` and
> `tests/models/hi3d`), which is a port of Hi3D v1.0 under the **Hi3D Open License Agreement 1.0**
> (not MIT) and is used by the `hi3d` provider only, and the ports of Apache-2.0 and
> BSD-3-Clause code listed in [LICENSE](LICENSE). See [Licence](#licence) for the Hi3D conditions.
> The Hunyuan3D ports (Hunyuan3D-2.1 shape and paint, Hunyuan3D-2mv) are **not** in this package;
> they are the separate package `gufo3d_hunyuan`, whose licence does not apply in the European
> Union, the United Kingdom and South Korea.

**Status: development, version 0.4.0 (December 2026).** The models are providers of Gufo's
experimental `object_generation` capability (`gufo serve object-generation`,
`POST /v1/3d/generations`), added upstream in gufo-org/gufo#1832.

0.4.0 is the first release of this package without the Hunyuan3D ports (releases 0.2.0 and 0.3.0
contained them under a registry entry that said MIT; they are withdrawn from the registry). Against
0.3.0 it also brings the changes below. The figures were measured on gfx1151 under Windows with
builds of 2026-12-22 that still contained the Hunyuan3D ports; they have not been measured again
with this tree.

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
- **Request meshes and images are untrusted input:** the GLB readers check every index, size and
  offset taken from the file (CPU tests with broken and mutated files, `ctest -R glb_malformed`);
  images with a side above 8192 px are refused (Gufo limits the pixel count, not the aspect ratio,
  and the preprocessors pad to a square of the longer side); Hi3D's voxeliser keeps one bit per
  voxel, so a mesh that repeats a large triangle no longer needs memory per face and voxel; the
  safetensors reader refuses malformed `data_offsets`.
- The input images of all models lose small detached alpha islands before cropping; geometry log
  lines for TripoSG.

Earlier measurements (0.2.0 / 0.3.0, gfx1151, Windows): TripoSG and TRELLIS.2 (model and print GLB)
bit-identical to 0.1.0, Hi3D the same form (F-score@0.005 0.9998), Hi3D at 1024 214 s;
Direct3D-V3 222 s up to 1024 and 590 s up to 1536 with parity against the original code (see
docs/models/direct3d-v3.md).

| Item | Value |
| --- | --- |
| Registry name | `gufo3d`: providers `triposg`, `trellis2`, `hi3d`, `direct3d` (capability `object_generation`, experimental) |
| Maintainer | [@D3rPapst](https://github.com/D3rPapst) |
| Extension API | `>= 0.3.82` (the experimental media capabilities of gufo-org/gufo#1832) |
| Platforms | windows (AMD Strix Halo, `gfx1151`); Linux untested, not claimed |
| Weights | converted safetensors, not bundled (see [Models](#models)) |
| License | `MIT AND Apache-2.0 AND BSD-3-Clause AND LicenseRef-Hi3D-Open-License-1.0`: MIT except `src/models/hi3d` (Hi3D Open License 1.0) and the ported Apache-2.0 / BSD-3-Clause parts, see [LICENSE](LICENSE); weights under their own licences |

## Serve

One server runs one model. Gufo picks the provider whose probe claims `--model`:

```powershell
gufo serve object-generation --model <models>\triposg\triposg.safetensors
gufo serve object-generation --model <models>\trellis2 --trellis2-texture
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
| `image` | all, required | PNG with alpha (the object cut out), or JPEG/WebP; each side at most 8192 px |
| `seed`, `steps` | all | sampler seed (default 42) and steps (TripoSG 50, TRELLIS.2 12, Hi3D 25, Direct3D-V3 15 per stage; at most 200) |
| `guidance` | triposg, direct3d-v3 | CFG scale (default 7 / 4, 0..30) |
| `response_format` | all | `glb` (default) or `stl` (the print step's binary STL, millimetres, Z up) |
| `gufo.resolution` | all | TripoSG 256 / 512 / 1024 (default) / 1536 / 2048, TRELLIS.2 512 / 1024 / 1536, Hi3D and Direct3D-V3 512 / 1024 / 1536 |
| `gufo.max_faces` | all | decimate to at most this many faces (default 200 000, Direct3D-V3 4 000 000; 0 keeps all) |
| `gufo.max_tokens` | direct3d-v3 | most 8^3 SDF patches per stage (1..180 000, default 180 000) |
| `gufo.image_size`, `gufo.num_tokens` | triposg | experimental: DINOv2 input 224 (default) or another multiple of 14 up to 518 (238 … 518) and latent tokens 2048 (default) / 4096; sizes the model was not trained with, see [triposg](docs/models/triposg.md#input-size-experimental) |
| `gufo.view_2` .. `gufo.view_4` | trellis2 | further views of the same object (base64 or data URL) |
| `gufo.multi_mode` | trellis2 | `stochastic` (default) or `multidiffusion` for several views |
| `gufo.texture`, `gufo.texture_size` | trellis2 | texture flow (server started with `--trellis2-texture`); 0 = vertex colours, else baked PBR textures |
| `gufo.mesh` | hi3d, direct3d-v3, required | the coarse mesh to refine: base64 GLB or data URL |
| `gufo.print_ready` | all | return the print GLB (one watertight body, millimetres) instead of the model's mesh |
| `gufo.print_height_mm` / `gufo.print_eye_height_mm` | all | print size: total height, or sole-to-eye height (default 28 mm); `gufo.print_eye_ratio` 0.5..1 |

`GET /v1/models` lists the fields and options each model accepts; any other field returns 400
before a job is queued. The job's `gufo.telemetry` carries the mesh statistics, timings, the
print check (`watertight`, size in mm) and the attribution text the model licences ask for.

Hi3D and Direct3D-V3 refine a mesh another model made. Run a shape model first (`triposg` or
`trellis2`, or a model of another package), then send its GLB as `gufo.mesh` together with the
same image to a `hi3d` or `direct3d-v3` server.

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
- **No attribution field.** Hi3D and DINOv3 (TRELLIS.2, Direct3D-V3) ask for notices; they are in
  the job telemetry, not in `GET /v1/models`.
- Progress is covered (`MediaProgress`); the runners report one share of the whole job, so
  `progress` rises steadily across phases.

## Models

| Model ID | What it does | Original | Licence | Converted weights |
| --- | --- | --- | --- | --- |
| `triposg` | image → shape (GLB) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT | [D3rPapst/triposg-gufo](https://huggingface.co/D3rPapst/triposg-gufo) (3.9 GB) |
| `trellis2` | image (1-4 views) → shape with vertex colours or PBR textures, 512 / 1024 / 1536 | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT | [D3rPapst/trellis2-gufo](https://huggingface.co/D3rPapst/trellis2-gufo) (9.8 GB) + DINOv3 (convert yourself) |
| `hi3d` | coarse mesh + image → fine closed mesh (shape only) | [hi3d-official/Hi3Dv1.0](https://huggingface.co/hi3d-official/Hi3Dv1.0) | Hi3D Open License 1.0 ("Powered by Hi3D 1.0", see [Licence](#licence)) | official safetensors, no conversion |
| `direct3d-v3` | aligned coarse mesh + image → fine mesh (shape only), 512 / 1024 / 1536 | [wushuang98/Direct3D-V3-1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1) | MIT; image encoder DINOv3 License | official safetensors, no conversion, + the gated DINOv3 ViT-H+/16 |

The two converters (`tools/triposg/convert_hf_to_gufo.py`, `tools/trellis2/convert_hf_to_gufo.py`)
use the Python standard library and numpy; nothing from a model folder is executed. The reference
scripts under `tools/*/referenz/` are only for the parity checks against the original code and
need PyTorch and a clone of that code.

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

# Hi3D: the official files are read directly
hf download hi3d-official/Hi3Dv1.0 --local-dir <models>\Hi3Dv1.0

# Direct3D-V3: official files (1536 optional) and the gated DINOv3 ViT-H+/16 beside them
hf download wushuang98/Direct3D-V3-1.1 --local-dir <models>\wushuang98\Direct3D-V3-1.1
hf download facebook/dinov3-vith16plus-pretrain-lvd1689m --local-dir <models>\facebook\dinov3-vith16plus-pretrain-lvd1689m
```

Per-model notes (architecture, measurements against the PyTorch references, limits):
[triposg](docs/models/triposg.md), [trellis2](docs/models/trellis2.md),
[hi3d](docs/models/hi3d.md), [direct3d-v3](docs/models/direct3d-v3.md).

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
cmake --build build/windows-release --target gufo gufo3d_hi3d_gpu_test gufo3d_direct3d_v3_gpu_test
```

Without zlib (upstream Gufo) the PNG textures are compressed by a small built-in deflate.

Other extensions can build on this one: `extension.cmake` exports the libraries as
`gufo::gufo3d_<name>` for extensions that list `"gufo3d"` in `depends` and are compiled into the
same Gufo. The companion package `gufo3d_hunyuan` does that:

```powershell
cmake --preset windows-release "-DGUFO_EXTENSIONS=gufo3d;gufo3d_hunyuan" "-DGUFO_EXTENSION_DIRS=D:/path/to/3d-gufo-extension;D:/path/to/gufo3d-hunyuan"
```

## Layout

| Path | Content |
| --- | --- |
| `src/models/triposg` | DINOv2-L, rectified-flow DiT, shape VAE, SDF grid, marching cubes, decimation, GLB |
| `src/models/trellis2` | sparse voxel engine, DINOv3, flow DiTs, sparse decoders, dual-grid mesh, texture baking (xatlas) |
| `src/models/hi3d` | Hi3D flow transformer, PTv3 decoder, FlexiCubes, voxelization, refinement ladder (**Hi3D Open License 1.0, not MIT**) |
| `src/models/direct3d_v3` | Direct3D-V3 DINOv3 ViT-H+, sparse SDF transformer with pixel-attention decoder, patch voxelisation, sparse marching cubes, cascade |
| `src/core/hip`, `src/core/numeric` | general HIP building blocks (device arrays, GEMMs, LayerNorm, attention, allocator) and a PyTorch-compatible random generator, shared by the models; MIT |
| `src/models/gufo3d` | safetensors reader and the vendored Qwen-Image BF16 HIP runtime (`gufo3d_qi`) |
| `src/core/mesh`, `src/core/image` | print step, checked GLB access and the GLB scene reader; alpha cleanup and the image side limit |
| `tests/` | CPU tests (`ctest -L gufo3d`), PyTorch dump comparisons and GPU checks (built on request) |
| `tools/` | weight converters and reference scripts |
| `src/provider` | the `object_generation` providers: probes, request checks, print step, result |
| `docs/benchmarks/` | one `benchmarks.json` per served model for the registry (see [Benchmarks](#benchmarks)) |

## Status and gaps

- CPU: the model tests and the provider tests (request checks, mapping, progress, cancellation,
  print step, probes, broken GLB files) run without weights: `ctest -L gufo3d`.
- HIP (`gfx1151`, Windows): the measurements above were taken with builds that still contained the
  Hunyuan3D ports. After the split (2026-12-24) the same requests were sent to the worker from
  before the split and to one built from this tree: TripoSG gave bit-identical files; Hi3D
  differs between two starts of the same worker already, before and after alike. Benchmarks:
  [docs/benchmarks](docs/benchmarks/README.md).
- `gufo extension install <local clone>@<commit>` built, loaded and listed the module on Windows
  against Gufo `main` (Extension API 0.3.135) for an earlier commit of 0.4.0 (2026-12-28); it has
  not been repeated for this commit. Not yet run: Linux, other GPUs.
- The request mapping (`src/provider/object_runner.*`) also knows the request fields of the three
  models that the companion package `gufo3d_hunyuan` registers (`hunyuan3d-2.1`, `hunyuan3d-2mv`,
  `hunyuan3d-2.1-paint`). It is request plumbing written for this project; this package registers
  no provider for them and contains no code derived from Tencent's sources (the optional flash
  extraction path of the TripoSG port, which followed TripoSG's FlashVDM-derived functions, was
  removed for this release).
- Version 0.1.0 was a `"kind": "library"` extension for hosts with their own 3D service; Gufo builds
  before the experimental media capabilities cannot configure 0.2.0 or later.

## Benchmarks

One gufo `benchmarks.json` per served model (category `3d`) is in `docs/benchmarks/<model>/`, for
`triposg`, `trellis2`, `hi3d` and `direct3d-v3`; [docs/benchmarks/README.md](docs/benchmarks/README.md)
has the numbers per test object, how they were measured and what is not measured (loading time;
the cup for `hi3d` and `direct3d-v3`).

## Licence

SPDX: `MIT AND Apache-2.0 AND BSD-3-Clause AND LicenseRef-Hi3D-Open-License-1.0`. [LICENSE](LICENSE)
says which files fall under which licence, [NOTICE](NOTICE) lists every ported project, and the
full texts are in `licenses/`.

- **MIT:** everything not named below, including the ports of TripoSG, TRELLIS.2, TRELLIS and
  Direct3D-V3 (all MIT upstream), the mesh steps that follow CuMesh (MIT) and the vendored xatlas.
- **`src/models/hi3d` is not MIT** (nor are `tools/hi3d` and `tests/models/hi3d`). It is a port of
  the Hi3D v1.0 inference code, used by the `hi3d` provider only: no other model includes a file
  from it, and the building blocks Hi3D shares with Direct3D-V3 are the MIT code in
  `src/core/hip` and `src/core/numeric`. A build of this package still contains the `hi3d`
  provider. It is licensed
  under the [Hi3D Open License Agreement Version 1.0](licenses/hi3d.txt)
  ([upstream copy](https://github.com/hi3d-official/Hi3Dv1.0/blob/main/LICENSE)). Read the
  agreement; these are the conditions that matter most when you use or pass on the `hi3d` provider:
  - **Distribution (section 4).** If you distribute this code or a build that contains it, give
    every recipient the full text of the agreement or a lasting, free link to it; keep the
    copyright, patent and attribution notices; say prominently which files you modified; include a
    readable NOTICE file with the notice of section 8.2 (it is in [NOTICE](NOTICE)) and the
    third-party notices; do not restrict the recipients' rights in the unmodified parts, and pass
    the Acceptable Use Policy (section 6, Schedule 1) on as an enforceable condition.
  - **Branding (section 7).** A commercial product or service that integrates Hi3D must display
    **"Powered by Hi3D 1.0"** clearly and with reasonable prominence (in the interface, on an About
    page or in the acknowledgements; for an API or backend in the main customer documentation),
    linked to http://hi3d.ai/ where a link is possible. The `hi3d` runner returns this text as
    `attribution` in each job's telemetry.
  - **Scale (section 5).** Once one or more related products or services exceed **200,000 monthly
    active users** in a calendar month or reach **USD 1,000,000 of monthly revenue**, you must
    notify the licensor within sixty days and apply for a separate written licence.
  - The parts of that directory that come from other projects keep their licences: FlexiCubes
    tables (Apache-2.0), and the TRELLIS, Point Transformer V3 and O-CNN parts (MIT).
- **Apache-2.0:** the DINOv3 encoder ports (`src/models/trellis2/dinov3*`,
  `src/models/direct3d_v3/dino.*`) follow `DINOv3ViTModel` of Hugging Face Transformers
  (`licenses/transformers.txt`); the DINOv2 encoder follows `Dinov2Model` (DINOv2:
  `licenses/dinov2.txt`).
- **BSD-3-Clause:** the Lewiner marching cubes ported from scikit-image
  (`licenses/scikit-image.txt`).

**Model weights are not included and keep their own licences.** TRELLIS.2 and Direct3D-V3 need
Meta's DINOv3 weights, which are gated and under the [DINOv3 License](licenses/dinov3.txt)
("Built with DINOv3"); the Hi3D weights are under the Hi3D Open License Agreement. The runners
return the notices these licences ask for as `attribution()`, and the providers put them into each
job's telemetry.

This package contains no code derived from Tencent's sources (Hunyuan3D, FlashVDM). The
Hunyuan3D ports are the separate package `gufo3d_hunyuan`.

# 3d-gufo-extension

Image to 3D for [Gufo](https://github.com/gufo-org/gufo): native C++/HIP ports of
TripoSG, TRELLIS.2, Hunyuan3D-2.1 (shape) and the Hi3D mesh refiner, plus a print step that
turns any result into one watertight body (STL, or GLB with vertex colours) at a chosen
height in millimetres. No Python and no PyTorch at run time.

> Written with AI assistance (Claude Code). The code comes from the
> [gufo-studio-windows](https://github.com/D3rPapst/gufo-studio-windows) fork, where it runs
> behind `gufo serve objekt`.

**Status: development, version 0.1.0 (December 2026).** The CPU libraries and 25 CPU tests
build and pass as an external extension against upstream Gufo v0.39.0 and against
gufo-studio-windows (Windows 11, clang-cl). The HIP runners build for `gfx1151`; on the GPU,
Hunyuan3D-2.1 gives a bit-identical mesh to the in-tree build and Hi3D the same form (see
[Status and gaps](#status-and-gaps)).

| Item | Value |
| --- | --- |
| Registry name | `gufo3d` (library extension, no provider yet) |
| Maintainer | [@D3rPapst](https://github.com/D3rPapst) |
| Extension API | `>= 0.3.0` (built against Gufo v0.39.0 and gufo-studio-windows 2.2.22) |
| Platforms | windows (AMD Strix Halo, `gfx1151`); Linux untested, not claimed |
| Weights | converted safetensors, not bundled (see [Models](#models)) |
| License | MIT (this code); model code and weights under their own licences, see NOTICE |

## Why a library extension

Gufo's extension API has a fixed set of capabilities (text, embeddings, speech, image,
video, decision, rerank) and extensions cannot add new ones. A 3D job returns a GLB file and
runs for minutes, which fits none of them. Until Gufo has a 3D capability, this repository
is a `"kind": "library"` extension: it builds the model libraries and their tests inside any
Gufo tree, and a host links them into its HTTP service. In gufo-studio-windows that service
is `gufo serve objekt` (`POST /v1/3d/generations`, asynchronous jobs with progress, GLB,
preview PNG, `print.stl` / `print.glb`); [host/README.md](host/README.md) describes the
change that makes it use this repository.

## Models

| Model ID | What it does | Original | Licence | Converted weights |
| --- | --- | --- | --- | --- |
| `triposg` | image → shape (GLB) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT | [D3rPapst/triposg-gufo](https://huggingface.co/D3rPapst/triposg-gufo) (3.9 GB) |
| `trellis2` | image (1-4 views) → shape with vertex colours or PBR textures, 512 / 1024 / 1536 | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT | [D3rPapst/trellis2-gufo](https://huggingface.co/D3rPapst/trellis2-gufo) (9.8 GB) + DINOv3 (convert yourself) |
| `hunyuan3d-2.1` | image → closed coarse shape | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | Tencent Hunyuan 3D 2.1 Community License (**not valid in the EU, UK and South Korea**) | convert yourself, not published |
| `hi3d` | coarse mesh + image → fine closed mesh (shape only) | [hi3d-official/Hi3Dv1.0](https://huggingface.co/hi3d-official/Hi3Dv1.0) | Hi3D Open License 1.0 ("Powered by Hi3D 1.0") | official safetensors, no conversion |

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

# Hi3D: the official files are read directly
hf download hi3d-official/Hi3Dv1.0 --local-dir <models>\Hi3Dv1.0
```

Per-model notes (architecture, measurements against the PyTorch references, limits):
[triposg](docs/models/triposg.md), [trellis2](docs/models/trellis2.md),
[hunyuan3d](docs/models/hunyuan3d.md), [hi3d](docs/models/hi3d.md).

## Print step

`src/core/mesh/print_ready.*` closes a mesh by voxels, runs marching cubes, snaps the result
back onto the original surface, smooths it (Taubin), keeps the vertex colours, scales it to a
total height (or a sole-to-eye height for figures) and writes a binary STL (Z up,
millimetres) and a print GLB. It is CPU only and has no dependencies.

## Build with Gufo

```powershell
# CPU (libraries, stub runners, tests)
cmake --preset windows-cpu-test -DGUFO_EXTENSION_DIRS=D:/path/to/3d-gufo-extension
cmake --build --preset windows-cpu-test --target gufo3d_trellis2_texture_bake_test --parallel 4
ctest --test-dir build/windows-cpu-test -L gufo3d --output-on-failure

# HIP (gfx1151): the GPU runners and the on-request GPU checks
cmake --preset windows-release -DBUILD_TESTING=ON -DGUFO_EXTENSION_DIRS=D:/path/to/3d-gufo-extension
cmake --build build/windows-release --target gufo3d_hunyuan3d_gpu_test gufo3d_hi3d_gpu_test
```

On gufo-studio-windows also pass its `extensions-ours` folder in `GUFO_EXTENSION_DIRS`.
Without zlib (upstream Gufo) the PNG textures are compressed by a small built-in deflate.

## Layout

| Path | Content |
| --- | --- |
| `src/models/triposg` | DINOv2-L, rectified-flow DiT, shape VAE, SDF grid, marching cubes, decimation, GLB |
| `src/models/trellis2` | sparse voxel engine, DINOv3, flow DiTs, sparse decoders, dual-grid mesh, texture baking (xatlas) |
| `src/models/hunyuan3d` | Hunyuan3D-2.1 preprocessing, sampler, hierarchical decoding, floater removal (on the TripoSG classes) |
| `src/models/hi3d` | Hi3D flow transformer, PTv3 decoder, FlexiCubes, voxelization, refinement ladder |
| `src/models/gufo3d` | safetensors reader and the vendored Qwen-Image BF16 HIP runtime (`gufo3d_qi`) |
| `src/core/mesh` | print step |
| `tests/` | CPU tests (`ctest -L gufo3d`), PyTorch dump comparisons and GPU checks (built on request) |
| `tools/` | weight converters and reference scripts |
| `host/` | how a Gufo host serves these models |

## Status and gaps

- CPU: 25 tests without weights pass against Gufo v0.39.0 and gufo-studio-windows.
- HIP (`gfx1151`, 4 Dec 2026): Hunyuan3D-2.1 at 512, seed 42 gives a bit-identical mesh to
  the in-tree build of gufo-studio-windows (623 688 faces, 166 s). Hi3D refine to 1024 gives
  the same form, not the same bits (Chamfer 0.13 % of the diagonal against the in-tree build,
  0.12 % against PyTorch, 192 s). TripoSG and TRELLIS.2 are not yet compared on the GPU from
  this repository.
- Host: a gufo-studio-windows branch that builds `gufo serve objekt` from this repository
  instead of its in-tree copies passes its CPU tests; the GPU check of that `gufo.exe` is
  still to do.
- Serving: needs a host with a 3D service (gufo-studio-windows) or a future Gufo 3D
  capability; `gufo extension install` does not apply to library extensions.
- Not tested: Linux, other GPUs, installing into a fresh prefix.

## Licence

MIT for the code in this repository (see LICENSE). The ported model code follows the
licences listed in NOTICE, with the full texts in `licenses/`: TripoSG, TRELLIS.2 and TRELLIS
(MIT), DINOv3 (DINOv3 License), DINOv2 (Apache-2.0), CLIP (MIT), Hi3D (Hi3D Open License 1.0,
with its notice and third-party index), FlexiCubes (Apache-2.0), Hunyuan3D-2.1 (Tencent
Hunyuan 3D 2.1 Community License and Tencent's notice file) and xatlas (MIT). Model weights
are not included and keep their own licences.

The Hunyuan3D-2.1 licence does not apply in the European Union, the United Kingdom and South
Korea, and its use restrictions (sections 5(a) and 5(b), Acceptable Use Policy) bind
everyone who uses the converted weights. Hi3D asks for "Powered by Hi3D 1.0" in products and
TRELLIS.2 for "Built with DINOv3"; the runners return these texts as `attribution()`.

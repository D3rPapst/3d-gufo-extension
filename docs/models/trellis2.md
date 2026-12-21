# TRELLIS.2 image to textured 3D

`gufo serve objekt` with `trellis2 = DIR` runs TRELLIS.2-4B (Microsoft Research, MIT)
natively: image to GLB with vertex colours or texture over the 512 path (sparse-structure
flow, shape flow, texture flow and the three sparse decoders), and over the original's
`1024_cascade` / `1536_cascade` pipelines when the 1024 flows are installed.
`POST /v1/3d/generations {model: "trellis2", image | images, steps, seed, resolution,
multi_mode, max_faces, texture, preview}`; status, content and preview reads as for
[TripoSG](triposg.md).

## Resolution and several views (branch `feat/trellis2-hq`)

| Field | Values | Meaning |
|---|---|---|
| `resolution` | `512` (default), `1024`, `1536` (`256` is served at 512) | `1024` / `1536` = the original `1024_cascade` / `1536_cascade`: the 512 shape flow, the shape decoder's subdivision levels give the voxels on the 512 grid, they are quantised to a 64³ / 96³ token grid, the shape (and texture) flow 1024 runs there with DINOv3 tokens of the 1024 px image, the decoders build the mesh on the 1024 / 1536 grid. Above 49 152 tokens a 1536 request steps down by 128 (1408, 1280, 1152, 1024) like the original; the grid used is `data[0].resolution`, the token count `data[0].tokens`. Without the 1024 files the worker answers 400 `invalid_resolution` for 1024 / 1536. |
| `images` | array of 1-4 base64 PNGs with alpha or data URLs, instead of `image` | Views of the same object (front, sides, back). Each view is cropped to its own alpha box and encoded by DINOv3; every flow is conditioned on all views. `image` and `images` together are 400 `invalid_images`; more than 4 are 400 `too_many_images` (TripoSG takes one image). |
| `multi_mode` | `stochastic` (default), `multidiffusion` | Only with several views. `stochastic` (TRELLIS v1 `run_multi_image`, PR microsoft/TRELLIS.2#104): step *i* of every flow uses view *i* mod *n*, the same cost as one image. `multidiffusion` (PR #104): the conditional predictions of all views are averaged every step, then CFG; *n* + 1 model calls per guided step. Other values are 400 `invalid_multi_mode`. |

The job snapshot carries `views` (and `multi_mode` with several views). Requests without
the new fields behave as before. Higher resolutions keep far more detail before the
decimation: raise `max_faces` (default 200 000) to keep it in the GLB. Four 1 MB PNGs
fit the worker's default request limit of 8 MB; larger sets need `max-request-bytes`.

The 1024 flows are loaded on the first 1024 / 1536 request (a few seconds) and stay
resident: +4.8 GB GPU next to the 512 weights. Memory and time at 1024 / 1536 are not
measured yet.

**MCP:** `objekt_3d` takes `aufloesung` 256 | 512 | 1024 | 1536, `weitere_ansichten`
(up to 3 more views, sent as `images` with `bild` first) and `multi_modus`.

**Not in release 2.1.0.** The worker and its converter are on the fork branch `feat/trellis2`
(merged with 2.1 as `feat/trellis2-21`); the router side (`/v1/3d/generations`) is in 2.1.0.

**Built with DINOv3.** The image encoder is DINOv3 ViT-L/16 (Meta), gated on Hugging Face
under the DINOv3 License. It is not part of the published weights; convert it yourself (below).

## Mesh extraction and export

The shape decoder's flexible dual grid is turned into triangles exactly like the original's
inference path (`o_voxel.convert.flexible_dual_grid_to_mesh`: one vertex per voxel, one quad
per flagged edge whose four voxels are active, split by the softplus weights, no winding). That
surface is not a mesh you can export: it has holes where the predicted edge flags disagree,
half of its quads face inwards, and thin parts (hair strands, sleeves, ears) are sheets whose
front and back share the same voxel vertices, which gives edges with four faces and normals that
cancel out (dark spots). The original never exports it directly: its GLB export
(`o_voxel.postprocess.to_glb(..., remesh=True, remesh_band=1, remesh_project=0)` in `example.py`
and `app.py`) fills small holes and then rebuilds the surface with CuMesh
`remesh_narrow_band_dc` before simplifying.

Since 0.3.1 the worker does the same on the CPU (`src/models/trellis2/remesh.cpp`): the unsigned
distance to the raw triangles is evaluated on a sparse grid around the surface (8^3 bricks), the
level set "distance = one cell" is extracted by dual contouring, so the result is closed and
consistently wound one cell outside the raw surface. Two additions over the original: grid
corners not reachable from the outside are filled (only the outer shell is kept; the original
also keeps the inner offset shell inside the object), and the inside/outside field is made
well-composed before contouring, so there are no non-manifold edges either. Pieces below
0.02 % of the faces are dropped, then the quadric decimation runs to `max_faces` (it keeps closed
manifold meshes closed and manifold).

| Variable | Default | Meaning |
|---|---|---|
| `GUFO_TRELLIS2_REMESH` | on | `0` exports the raw dual-grid surface as before 0.3.1 |
| `GUFO_TRELLIS2_REMESH_MAX_RES` | `1024` | remesh grid cap (`0` = the decoder grid, 1536 for `resolution: 1536`) |
| `GUFO_TRELLIS2_DUMP_RAW` | unset | writes the raw mesh (GTRM, see `remesh.hpp`) for `remesh_test` |

**Decimation.** The original simplifies with CuMesh `simplify` (`thresh` sweep, cost = quadric of
the planes currently around the edge + `1e-2 * length^2` + `1e-3 * skinny * length^2`, midpoint).
The worker uses the same cost terms in its greedy edge collapse (memoryless quadric, length and
skinny terms, link condition and flip check as before) with a length weight of 0.1: with the
classic accumulated quadric (2.2.31) smooth parts such as the head or the trouser legs ended as
few large flat triangles while the hair kept the budget. Measured on a real 512 figure (2.48 M
remeshed faces -> 200 k): share of the area covered by the largest 10 % of the triangles 48.9 %
(classic) -> 25.1 %, longest edge 59 -> 24 cells of 1/1024, face normal error against the dense
surface unchanged (4.1-4.2 degrees area-weighted). The memoryless cost needs no per-vertex
quadrics, candidates are built once per edge without a global edge set and costed in parallel:
11.6 M faces (1024 remesh) -> 500 k in 130 s, peak 2.3 GB for the whole test process (classic
accumulated quadric with edge set: 178 s, 3.3 GB). A 1536 remesh (`GUFO_TRELLIS2_REMESH_MAX_RES=0`,
about 27 M faces) needs roughly twice that; keep the default cap 1024 on machines with little
free host RAM.
Note that the decoder surface itself is faceted in places (flat patches on the head, also in the
raw dual-grid mesh); the decimation does not add these.

**Normals.** The GLB normals are computed across UV seams (the copies of a vertex on different
charts share the faces of the welded vertex), with a crease angle of 60 degrees
(`GUFO_TRELLIS2_NORMAL_CREASE`, 180 = fully smooth like the original). Before, every chart border
of the box unwrap was a crease (seam copies 18.7 degrees apart on average, p90 42 degrees, on the
1024 figure), which shows as blocks in three.js.

| Variable | Default | Meaning |
|---|---|---|
| `GUFO_TRELLIS2_DECIMATE` | CuMesh-like | `classic` = accumulated quadric (2.2.31) |
| `GUFO_TRELLIS2_DECIMATE_LENGTH` | `0.1` | weight of the edge length term (CuMesh: 0.01) |
| `GUFO_TRELLIS2_NORMAL_CREASE` | `60` | crease angle of the GLB normals in degrees |

The job telemetry carries `mesh: {remesh_resolution, open_edges, nonmanifold_edges, components}`.
Measured on the CPU of the 64 GB Strix Halo (OpenMP, 16 threads) with a 512 figure: remesh
2.9 M faces in 3-4 s, decimation to 500 000 faces 23 s; at 1024 the remesh of a 0.6 M-face input
took 28 s and 0.7 GB.

## Texture baking

With `texture_size > 0` the final mesh is unwrapped (box projection, see `texture_bake.hpp`) and
the texture decoder's voxel attributes (base colour, metallic, roughness, alpha; decoder output
`x * 0.5 + 0.5`) are baked into a base colour and a metallic-roughness texture (G roughness,
B metallic). As in `o_voxel.postprocess.to_glb`:

- every texel position is first projected onto the **raw decoder surface** (the original uses
  cuBVH `unsigned_distance` on the mesh it got from the decoder) and the attributes are sampled
  there trilinearly (voxel centres at `(c + 0.5) / res - 0.5`, normalised over the active corners,
  like flex_gemm `grid_sample_3d`). The remeshed surface lies one cell outside the voxels; sampling
  there hit no active corner for about 10 % of the positions (nearest-voxel fallback, blocky
  colours) and otherwise only the outermost voxel layer;
- values are clipped to [0, 1] after the interpolation, no gamma conversion (the values are
  written as they come, the glTF base colour texture is read as sRGB by viewers, as for the
  original);
- empty texels are filled: 8 texels of dilation around the charts, then a pull-push fill of the
  whole atlas (the original runs `cv2.inpaint` over every empty texel). Black background would
  bleed into the mip levels and darken the model when seen from a distance;
- the material is `metallicFactor 1`, `roughnessFactor 1` with the textures, i.e. the model's
  metallic prediction is used unchanged, as in the original.

| Variable | Default | Meaning |
|---|---|---|
| `GUFO_TRELLIS2_TEX_PROJECT` | on | `0` samples at the exported surface (before 0.3.2) |
| `GUFO_TRELLIS2_METALLIC_SCALE` | unset | overrides the request option `metallic_scale` (0..1) |
| `GUFO_TRELLIS2_DUMP_ATTRS` | unset | writes the voxel coordinates and attributes (GTRA, see `texture_bake.hpp`) |

**Metallic.** The 1024 texture flow (used for `resolution` 1024 and 1536) often predicts metal on
cloth and skin; the original shows the same (microsoft/TRELLIS.2#207: suit metallic 0.0-0.84
depending on seed and matte, 512 flow fine). Measured on a cartoon figure: mean voxel metallic
0.94 at 1024 and 1536. Channel order (`base_color 0:3, metallic 3:4, roughness 4:5, alpha 5:6`),
scaling (`x * 0.5 + 0.5`) and clipping are those of the original. The request option
`metallic_scale` (0..1, default 1 = as the model) scales the metallic texture / factor; 0 gives a
non-metallic material.

**1536 colours.** At 1536 the texture flow runs on a 96^3 token grid (the 1024 flow was trained
on 64^3); on the same figure the mean voxel base colour came out about half as bright as at 1024
(0.27 / 0.21 / 0.20 against 0.52 / 0.41 / 0.37), already before baking. The code path is the same
as the original's `1536_cascade` (same flow, RoPE on the token coordinates, guided texture
decoder); whether the original darkens the same way is not verified. For textured results 1024 is
the safer choice.

The worker log has a line `texture: ... mean base colour ..., metallic ...` (over all voxels) and
`bake: ... projected ..., nearest-voxel ..., mean base colour ...` (over the covered texels); the
telemetry carries the same as `mesh.texture: {size, charts, coverage, projected_texels,
nearest_voxel_texels, unsampled_texels, voxel_mean, texel_mean}` (means as r g b metallic
roughness [alpha], 0..1). Keeping the raw surface for the projection costs host RAM: about 26
bytes per raw face (0.4 GB for the 14.7 M raw faces of a 1536 figure).

**Input images.** Every view first loses small detached alpha islands (8-connected parts of
alpha > 0 below 0.5 % of the largest): a few stray opaque pixels in the corners otherwise make
the original's crop (box of alpha > 0.8) the whole frame, and the object comes out small, flat
and with stray triangles at the corners. The telemetry reports `alpha_islands_dropped` and
`alpha_pixels_dropped` when that happened. This applies to every model of the extension.

## Files

One safetensors per part, tensor names unchanged except the per-head qk RMS gammas (flattened)
and the 3-D convolutions (one `[Co, 27*Ci]` layout); matrices BF16, the rest F32.
`tools/trellis2/convert_hf_to_gufo.py` (on the feature branch, run with `python -P -E`)
checks each source file (safetensors header, SHA-256 against the Hugging Face LFS id) and
records `gufo.trellis2.source`, `gufo.trellis2.source_file` and `gufo.trellis2.license`
in every output.

### Converted weights

The six Microsoft parts are published as
[D3rPapst/trellis2-gufo](https://huggingface.co/D3rPapst/trellis2-gufo) (9.8 GB, MIT, licence
text included; `trellis2-ss_dec` comes from microsoft/TRELLIS-image-large, also MIT).

```powershell
hf download D3rPapst/trellis2-gufo --local-dir <models>\microsoft\gufo-trellis2
```

| File | Size | Content |
|---|---:|---|
| `trellis2-ss_flow.safetensors` | 2.59 GB | sparse-structure flow DiT |
| `trellis2-ss_dec.safetensors` | 148 MB | sparse-structure decoder |
| `trellis2-shape_flow_512.safetensors` | 2.59 GB | shape flow DiT, 512 path |
| `trellis2-shape_dec.safetensors` | 949 MB | sparse shape decoder |
| `trellis2-tex_flow_512.safetensors` | 2.59 GB | texture flow DiT, 512 path |
| `trellis2-tex_dec.safetensors` | 949 MB | sparse texture decoder |
| `trellis2-shape_flow_1024.safetensors` | 2.59 GB | shape flow DiT, 1024 / 1536 cascade (optional) |
| `trellis2-tex_flow_1024.safetensors` | 2.59 GB | texture flow DiT, 1024 / 1536 cascade (optional, with texture) |

The two 1024 files are not in the published set yet; convert them from the Microsoft
snapshot (MIT):

```powershell
hf download microsoft/TRELLIS.2-4B ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json --local-dir <snapshot>
python -P -E tools\trellis2\convert_hf_to_gufo.py --trellis2 <snapshot> --out <models>\microsoft\gufo-trellis2 --parts shape_flow_1024,tex_flow_1024
```

**Add the image encoder yourself.** Accept Meta's terms at
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m),
download the snapshot (`hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir <snapshot>`)
and run

```powershell
python -P -E tools\trellis2\convert_hf_to_gufo.py --dinov3 <snapshot> --out <models>\microsoft\gufo-trellis2 --parts dinov3
```

That writes `trellis2-dinov3.safetensors` (1.21 GB, F32) next to the six files; keep a copy
of the snapshot's DINOv3 licence (`LICENSE.md`) beside it. Without this file the worker
cannot start.

## Router section

From the production preset of the 64 GB machine (`command` points at the build of the
feature branch):

```ini
[external/trellis2]
command = <gufo>\gufo.exe
args = serve objekt
trellis2 = <models>\microsoft\gufo-trellis2
trellis2-texture = true
root = <jobs>\trellis2
ttl = 86400
served-model-name = trellis2
max-request-bytes = 33554432
router-gpu-gb = 20
router-host-gb = 3
router-idle-seconds = 900
```

## Print-ready (druckfertig)

`print_ready: true` (with `print_eye_height_mm`, default 28, or `print_height_mm`) adds a
watertight, smooth single body in millimetres for miniature printing: `print.stl` (binary,
Z up, feet at z = 0) and `print.glb` (vertex colours, real size in metres), next to the normal
GLB. Fields and algorithm: [server.md](../internal/server.md) ("Print-ready 3D"). The step is
shared with TripoSG and runs on the CPU after the GPU work; on the /objekt/ page it is the
checkbox "druckfertig (geschlossen, glatt)" with "Augenhöhe / Gesamthöhe" in mm.

Measured (23 Nov 2026, CPU of the 64 GB Strix Halo, `gufo-mesh-print` on the 1024 four-view figure,
1 M faces): grid 398×141×729, 19 open slices closed, 1.51 M faces, watertight, one body, winding
consistent, 4.1 s, peak host RAM 0.54 GB (process private bytes). Against the Python reference
(`reparatur.py` v2, same parameters): volume −0.09 % (1536 figure +0.20 %), faces +0.05 %, mean surface
distance 0.3 voxel (p99 0.76 voxel).

## Measured

Strix Halo, 64 GB: GPU peak 19.3 GB with texture, host RAM 1.5-1.8 GB; 38-105 s per object
(chair 38 s, toy 64 s, cup 105 s; 12 Nov 2026).

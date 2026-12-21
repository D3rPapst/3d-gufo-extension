# TripoSG image to 3D

`gufo serve objekt` turns one image into a GLB mesh with TripoSG (Tripo and VAST AI
Research, MIT): DINOv2-L image encoder, rectified-flow DiT and the shape-VAE decoder,
natively on HIP. gufo uses the image's alpha channel or its own cut-out; the original
background remover (RMBG, non-commercial) is not needed and not included.

**Not in release 2.1.0.** The worker and its converter are on the fork branch `feat/triposg`
(merged with 2.1 as `feat/triposg-21`). The router side is in 2.1.0: `/v1/3d/generations`
wraps a `gufo serve objekt` worker as a job (see [server.md](../internal/server.md)).

`POST /v1/3d/generations {model: "triposg", image, steps, guidance, seed, resolution 256|512|1024|1536|2048,
max_faces}` answers 202 with a job; `GET /v1/3d/generations/{id}` is the status,
`.../content` the GLB, `.../preview` a three-view PNG. The router stores `model.glb`,
`preview.png` and `response.json` in the job and reports the capability `image_to_3d`.
`print_ready: true` (with `print_height_mm` for objects, or `print_eye_height_mm`) adds a
watertight, smooth body in millimetres as `print.stl` and `print.glb`, the same step as for
[TRELLIS.2](trellis2.md#print-ready-druckfertig).

## Files

One safetensors file with the prefixes `dino.*`, `dit.*` and `vae.*` (decoder only);
matrices BF16, norms, biases and tables F32. `tools/triposg/convert_hf_to_gufo.py`
(on the feature branch; standard library + numpy, nothing from the model folder is
executed) builds it from the Hugging Face snapshot and `tools/triposg/verify_gufo_file.py`
checks it.

### Converted weights

Published as [D3rPapst/triposg-gufo](https://huggingface.co/D3rPapst/triposg-gufo) (3.92 GB,
MIT, licence text included; source revision `2c1c516d`, metadata `gufo.triposg.source` /
`gufo.triposg.license` in the file).

```powershell
hf download D3rPapst/triposg-gufo --local-dir <models>\VAST-AI\TripoSG\gufo
```

| File | Size | Content |
|---|---:|---|
| `triposg.safetensors` | 3.92 GB | 1128 tensors (423 BF16, 705 F32): `dino.*`, `dit.*`, `vae.*` |

## Router section

From the production preset of the 64 GB machine (`command` points at the build of the
feature branch):

```ini
[external/triposg]
command = <gufo>\gufo.exe
args = serve objekt
model = <models>\VAST-AI\TripoSG\gufo\triposg.safetensors
root = <jobs>\objekt
ttl = 86400
served-model-name = triposg
max-request-bytes = 33554432
router-gpu-gb = 8
router-host-gb = 4
router-idle-seconds = 900
```

## Measured

Strix Halo, 64 GB: GPU 1.6 GB after loading, 6.7 GB peak; host RAM 3.9 GB; about 116 s per
object at resolution 512 (12 Nov 2026).

## Geometry extraction

As the original's `hierarchical_extract_geometry`: the decoder is queried on a dense 256³
grid; every lattice point with `|sigmoid(logit) * 2 - 1| < 1` in FP16 (about
`-9.01 < logit < 8.32`, FP16 saturates the sigmoid) or a sign change marks its voxels, the band
is widened by two coarse voxels and re-queried at 512³ (everything else is interpolated). The
surface comes from Lewiner marching cubes (a port of scikit-image's
`marching_cubes(method="lewiner")`, BSD-3), which resolves ambiguous faces by the saddle value
instead of always separating the inside corners, so one- or two-voxel thin parts (hair strands,
hems) stay attached. Up to 0.3.0 the band was `|logit| < 1` widened by one voxel and the classic
table was used, which broke thin parts into many loose pieces. `max_faces` (default 200 000,
0 = off, the original never decimates) uses edge collapses that keep every part.

**Resolution 1024.** Parts thinner than about one lattice spacing (rolled trouser hems, jacket
flaps) lose their inside samples and tear open at 512, whatever the marching cubes table: a
sheet 0.5 voxels thick is 60-70 % see-through at 512 and 0-2 % at the doubled lattice (CPU
study in `tests/models/triposg/thin_sheet_test.cpp`). `resolution: 1024` adds a third band level
(512 -> 1023 points per axis) that is queried and meshed block by block (`sdf_refine.hpp`), so no
1024³ grid is held: host memory stays around 0.5-1 GB plus the mesh (a few million faces before
decimation); the decoder sees about 2-3 times the queries of 512. `1536` and `2048` use the
same step with 3 or 4 fine cells per 512 cell (1534 / 2045 points per axis): about 2.3 / 4 times
the queries and faces of 1024 (all band cells of the 512 grid are refined at the finer factor).

**Dual marching cubes and the flash path.** The original's default (`use_flash_decoder=True`) is
`flash_extract_geometry`: 64 -> 127 -> 253 -> 505 points per axis, each level querying only the
points near the previous surface, the rest left NaN, then dual marching cubes (diso `DiffDMC`).
gufo has both natively: `dual_marching_cubes.hpp` (written from Nielson's paper: one vertex per
surface patch of a cell, faces resolved with the asymptotic decider, NaN cells skipped; the mesh
is closed but, as Nielson's DMC, not always manifold) and `extract_flash_grid`.

The worker log prints one line per object: `triposg: geometry path=… res=… band=… dilate=… mc=…
queries=… faces=… components=… largest=… open_edges=… skipped_quads=…`. Diagnostic switches
(worker environment, for A/B runs only): `GUFO_TRIPOSG_BAND=logit1` (old band),
`GUFO_TRIPOSG_DILATE=<n>`, `GUFO_TRIPOSG_MC=classic|join|lewiner|dmc`, `GUFO_TRIPOSG_DENSE=1` (whole
final grid without band: about eight times the decode time at 512, 1.07 G queries at 1024),
`GUFO_TRIPOSG_PATH=flash` (the original's flash path with DMC), `GUFO_TRIPOSG_RES=256|512|1024`
(overrides the request), `GUFO_TRIPOSG_ISO=<level>` (surface at that decoder value; positive
thickens), `GUFO_TRIPOSG_DUMP="x0,y0,z0,x1,y1,z1[,step]"` (several boxes separated by `;`) with
`GUFO_TRIPOSG_DUMP_DIR`: writes the raw decoder field in each box as `triposg_field_<k>.npy`
(float32, negative inside) plus a JSON with origin and step, for offline analysis.

# TripoSG image to 3D

`gufo serve objekt` turns one image into a GLB mesh with TripoSG (Tripo and VAST AI
Research, MIT): DINOv2-L image encoder, rectified-flow DiT and the shape-VAE decoder,
natively on HIP. gufo uses the image's alpha channel or its own cut-out; the original
background remover (RMBG, non-commercial) is not needed and not included.

**Not in release 2.1.0.** The worker and its converter are on the fork branch `feat/triposg`
(merged with 2.1 as `feat/triposg-21`). The router side is in 2.1.0: `/v1/3d/generations`
wraps a `gufo serve objekt` worker as a job (see [server.md](../internal/server.md)).

`POST /v1/3d/generations {model: "triposg", image, steps, guidance, seed, resolution 256|512|1024 (default since 2.2.32)|1536|2048,
max_faces, gufo: {image_size 224|238|…|518 (multiples of 14), num_tokens 2048|4096} (experimental, see [Input size](#input-size-experimental))}` answers 202 with a job; `GET /v1/3d/generations/{id}` is the status,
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

## Input size (experimental)

The original gives DINOv2 a 224 x 224 image (shortest edge 256, centre crop 224): 16 x 16 patches,
257 image tokens. A whole figure then has hands about 25 pixels wide and fingers about 2 pixels
thick; the model cannot see them and guesses. `gufo.image_size` (224 default, or any other multiple
of the patch size 14 up to 518: 238, 252, …, 504, 518) gives the same crop at a finer scale: resize
the shortest edge to round(size x 256 / 224), centre crop size, (size / 14)² + 1 image tokens (280:
resize 320, 401 tokens; 336: 384, 577; 448: 512, 1025; 518: 592, 1370). Any other value is refused
("multiple of 14 between 224 and 518"). The position table for 518 is the trained 37 x 37 table of
DINOv2 (`dino.embeddings.position_embeddings` in the weights file), for every size in between it
is resampled from it exactly as transformers' `interpolate_pos_encoding` does (bicubic, A = -0.75,
`scale_factor = (n + 0.1) / 37` for n patches per side, e.g. `32.1 / 37` at 448), the way the
converter baked the 224 table; 224 itself keeps the baked table (bit-identical to the default).
The sizes in between exist to measure where finer hands start to cost the rest of the figure. `gufo.num_tokens` (2048 default, `4096`) sets the number of latent
tokens.

**Deliberate difference, untrained input size.** DINOv2 itself was trained at 518, but the
TripoSG DiT has most likely only seen 257 image tokens in its cross attention, and the published
model was trained with 2048 latent tokens. More image tokens may give better hands or a worse
shape overall; this has to be measured per figure, nothing here is a quality claim. With the
default 224 / 2048 nothing changes (same preprocessing, same position table, same result).

Cost, estimated from the token counts (not measured): the DINOv2 pass goes from 0.6 s to a few
seconds (attention 16 x 1370² scores = 120 MB instead of 4 MB, about 0.2 GB of work buffers on the
GPU). In the DiT only the cross attention grows: 2049 x 1370 scores per head instead of 2049 x 257,
about two thirds of the self attention's size, and the key / value projections of the image
tokens, 2 x 50 forwards: expect the sampling to take 15-35 % longer (40 s at 224 on the 64 GB
machine) and a few hundred MB more GPU memory. Decoding and meshing, most of the time at 1024,
are unchanged. `num_tokens: 4096` quadruples the self attention and doubles everything else in
the DiT (about 2.5-3 times the sampling time) and doubles the decoder's cross attention (the
decoder queries half as many points per launch to keep its memory; about twice the decoding
time).

`GUFO_TRIPOSG_IMAGE_SIZE` and `GUFO_TRIPOSG_TOKENS` in the worker environment override the request
(for measurements). The worker log shows `triposg: conditioning image_size=… image_tokens=…
latent_tokens=…`, the result's extra JSON carries the same three values. Files without the trained
table (`dino.embeddings.position_embeddings`) only accept 224.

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

**Local level (default at 1024 and above).** Some thin shells never reach the surface at all: at
a rolled trouser hem the decoder field lies as a flat layer just above 0 (median gradient about
0.11 logit per 512 cell, normal surfaces rise by 0.4-0.8), so no lattice spacing closes the gap.
A global level of +0.45 (`GUFO_TRIPOSG_ISO=0.45`) closes it but turns hair into tufts and thickens
fingers. Instead, from resolution 1024 on, the 512 grid is searched for small flat plateaus: points
with `0 < v <= 0.45` and a gradient below 0.3 per coarse cell, 26-connected parts of at most 50 000
coarse points. Around these parts the level is raised smoothly up to +0.45 (full within two coarse
cells, fading over one more), elsewhere it stays 0. On field dumps of a chibi figure this closes
99 % of the hem cells that the global +0.45 closes (armpit 88 % of 89 %) with 35-48 % of its volume
change; the hair (one large plateau) changes 3 %, the hands 16 %. The original has no such step
(it extracts at level 0); this is a deliberate difference. The worker log shows `iso_local=…
plateau_points=… plateau_parts=… plateau_too_large=…` (`plateau_points` counts the points that raise the
level, without bridging points). Worker environment:
`GUFO_TRIPOSG_ISO_LOCAL=<raise>` (default 0.45, `0` turns it off; alias `GUFO_TRIPOSG_ISO_LOKAL`),
`GUFO_TRIPOSG_ISO_LOCAL_GRAD=<g>` (gradient limit per coarse cell, default 0.3),
`GUFO_TRIPOSG_ISO_LOCAL_MAX=<n>` (largest plateau part in coarse points, default 50000). At 256
and 512 nothing changes.

Blob guard: a small near-zero blob floating a few cells in front of the body (the decoder leaves
such blobs, minimum around -0.3 to -0.7) often sits in the same flat field; raising the level
there inflates it and fuses it to the body as a lump. Inside parts of the 512 grid next to raised
points with at most 500 points, a minimum of at least -1.5 and a compact shape (square root of
smallest / largest principal variance at least 0.3; flat cloth pieces and hair strands are below)
keep the base level around them: the weight is 0 up to the smallest radius that keeps the blob
separate on the coarse grid (plus one cell) and returns to full over three more cells. On the
chibi dumps this changes nothing but one hair bit. Log `blobs_guarded=…`; off with
`GUFO_TRIPOSG_ISO_LOCAL_GUARD=0`. Extraction settings do not close the hem: in the dumps the
field in the gap cells is 0.32-0.44 even at 2048 exact samples, so the level, not the band, matters.

Bridge guard: the ridge of a narrow open gap between two bodies (spread fingers, an arm close to
the body) looks like a plateau too. With the walls 2-4 coarse cells apart the field stays below
about 0.45 in the middle and the central difference cancels by symmetry, so the local level alone
fills the gap: fingers become mittens (measured: webs up to 1.8 coarse cells from either finger,
gone with `GUFO_TRIPOSG_ISO_LOCAL=0`; 1536 does not help, the plateaus come from the 512 grid).
A hem hole differs in two ways that the coarse grid shows: its walls are thin shells (field about
-0.3 inside), and the space behind it is closed by the leg or the body. A plateau point therefore
counts as *bridging* when, along the 13 lattice directions, (1) in one direction both sides hit
the inside within 3 coarse steps and fall below -0.6 within two more (two solid walls), and (2)
in one direction both sides reach a value above 3 within 8 steps without crossing the inside (open
to the outside on two opposite sides). Bridging points do not raise the level and the weights fade
out around them (0 within 3 coarse cells, full again 2 cells further). On the chibi field dumps no
plateau point of the trouser hem, jacket hem or armpit bridges (closed share unchanged: 99 / 99 /
88 %); on a field rebuilt from the mesh of a figure with thin fingers the webbing drops to 7-19 %
of its volume. This is a deliberate difference twice over: the original has no local level, and
a real opening a few cells wide between solid parts now stays open where 2.2.32 closed it. Log
`plateau_parts_bridging=… bridge_points=…` (and `bridge_points` in the result's extra JSON); off
with `GUFO_TRIPOSG_ISO_LOCAL_BRIDGE=0`; `GUFO_TRIPOSG_ISO_LOCAL_BRIDGE_WALL=<depth>` (default
0.6; lower catches thinner fingers but starts to hit cloth layers, 0.4 already costs a few percent
of the jacket hem) and `GUFO_TRIPOSG_ISO_LOCAL_BRIDGE_RADIUS=<cells>` (default 3) tune it. CPU test:
`BridgeGuardTest` in `tests/models/triposg/thin_sheet_test.cpp` (two cylinders stay apart, a hole
in a thin shell still closes, a hole in a thick slab stays open).

**Floaters.** After the enclosed parts, loose parts with fewer than 0.5 % of the faces of the
largest part are removed before decimation (as Hunyuan3D-2's `FloaterRemover`, own code): the
blobs above and broken-off hair bits (about 30 on the chibi, 1.5 % of the faces). Log
`floaters_removed=…`; `GUFO_TRIPOSG_FLOATERS=0` keeps them.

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

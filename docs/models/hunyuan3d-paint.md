# Hunyuan3D-2.1 Paint (texturing an existing mesh) - internal port

Written with AI assistance (Claude Code), 2026-12-20. Internal use only, not published.

Native C++/HIP port of the paint half of [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
(`hy3dpaint`, weights `tencent/Hunyuan3D-2.1` `hunyuan3d-paintpbr-v2-1`, `facebook/dinov2-giant`,
`RealESRGAN_x4plus`). A GLB and 1..4 reference images go in; the same triangles with xatlas UVs, a
2048 baseColor texture and a metallicRoughness texture come out. The remesh step of the original is
left out: positions are copied bit for bit and the triangle order stays, UV seams duplicate vertices.

## Request

Provider `hy3dpaint` (object_generation), model directory from `tools/hy3dpaint/convert.py`
(`hy3dpaint_unet`, `_vae`, `_dino`, `_esrgan` .safetensors, ~6 GB on the GPU):

    gufo serve object-generation --model <models>\tencent\Hunyuan3D-2.1-paint\gufo --max-request-bytes 134217728

- local fork route: `POST /v1/3d/paint {"model":"hunyuan3d-2.1-paint","mesh":"data:model/gltf-binary;base64,...",
  "images":["data:image/png;base64,...", ...],"seed":42}`, then `GET /v1/3d/paint/{id}` and `/content` (GLB)
- or `POST /v1/3d/generations` with `image` and `gufo.mesh` (+ `gufo.view_2..4`)
- `gufo.views` 6 (default) .. 9, `gufo.resolution` 512 (default) / 768, `steps` (15), `guidance` (3.0),
  `gufo.super_resolution` (true), `gufo.pbr` (true), `gufo.all_references` (true; false = only the first
  image goes into the reference attention, as in the original pipeline).

## Stages and checks

See `D:\claude\gufo-arbeit\hy3d-paint-port\PLAN.md` for the stage table, the parity numbers against
the original (`tools/hy3dpaint/ref/run_ref.py`, `gufo3d_hy3dpaint_gpu_test parity`) and timings.

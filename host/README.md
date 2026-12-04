# Serving gufo3d from a Gufo host

Written with AI assistance (Claude Code).

Gufo's extension API cannot add a capability, so the HTTP side of 3D lives in the host.

## gufo-studio-windows (`gufo serve objekt`)

The fork already has the service (`src/cli/serve/media/objekt_service.*`, `media_serve.cpp`):
`POST /v1/3d/generations`, job status, `/content` (GLB), `/preview` (PNG), `/print.stl`,
`/print.glb`, cancel. It uses the `ObjektRunner` interface from
`src/models/triposg/runner.hpp`, which this repository provides unchanged.

To build the service from this extension instead of the in-tree copies:

1. Remove `src/models/{triposg,trellis2,hi3d,hunyuan3d}`, `src/core/mesh` and the matching
   `tests/models/...`, `tests/core/mesh_print_ready_test.cpp` from the fork.
2. Apply `fork-media-cmake.patch` (links `gufo3d_*` instead of the in-tree targets and stops
   with a clear message when the extension is missing).
3. Add this repository to `GUFO_EXTENSION_DIRS` in every preset and release script.

Header paths stay the same (`src/models/triposg/runner.hpp` ...), so `objekt_service.*` and
`media_serve.cpp` need no change. Status (4 Dec 2026): done on a gufo-studio-windows branch.
The CPU build of `gufo.exe` with all discovered extensions links (the vendored Qwen-Image
runtime lives in namespace `gufo3d_qi`, so it does not clash with `gufo_qwen_image_21`),
`objekt_service_test`, `media_services_test` and the 25 `gufo3d.*` tests pass. The HIP build
of `gufo.exe` and a GPU run of `gufo serve objekt` per model are still to do.

Not built from this repository: the developer tools `gufo-mesh-print`,
`gufo-triposg-probe` and `gufo-trellis2-probe` (their sources are here; the fork built them
only on request).

## Upstream Gufo

Needs a core contract first. Sketch for a proposal (not filed):

- capability `object_generation` in `registry.hpp`, the manifest check and the docs;
- header `include/gufo/ext/object.hpp` with the runner contract of
  `src/models/triposg/runner.hpp` (`ObjektRequest`, `ObjektResult`, progress callback,
  cancel flag, `resolutions()`, `max_views()`, `needs_mesh()`, `attribution()`);
- `Registry::AddObjectProvider`, and a `gufo serve` route `/v1/3d/generations` with the
  asynchronous job store that gufo-org/gufo#1231 proposes for music.

Related: gufo-org/gufo#1066 (new extension capabilities).

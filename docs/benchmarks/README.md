# Benchmarks

The registry lists one gufo `benchmarks.json` per served model (category `3d`). Each file is
measured with a binary built from the release tree through `gufo serve object-generation` on
gfx1151 and checked with `python tools/registry.py benchmarks <file> gufo3d 0.4.0` of the
registry.

| Model | File | State |
| --- | --- | --- |
| `triposg` | `docs/benchmarks/triposg/benchmarks.json` | to be measured on the release tree |
| `trellis2` | `docs/benchmarks/trellis2/benchmarks.json` | to be measured |
| `hi3d` | `docs/benchmarks/hi3d/benchmarks.json` | to be measured |
| `direct3d-v3` | `docs/benchmarks/direct3d-v3/benchmarks.json` | to be measured |
| `unirig` | `docs/benchmarks/unirig/benchmarks.json` | to be measured |

A model without a file is left out of the registry release.

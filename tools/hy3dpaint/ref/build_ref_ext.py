#!/usr/bin/env python
# Builds the two C++ helpers of the ORIGINAL Hunyuan3D-2.1 paint code for the CPU reference
# (no CUDA): custom_rasterizer's CPU rasteriser (functions copied verbatim out of rasterizer.cpp /
# rasterizer.h, torch wrappers dropped, C ABI for ctypes) and mesh_inpaint_processor (pybind11,
# unchanged source). MSVC; holds D:\llm-modelle\gufo\.build-lock while compiling.
#   python -I build_ref_ext.py --src <Hunyuan3D-2.1>/hy3dpaint --out <dir>
# KI-unterstuetzt (Claude Code), 20.12.2026.
import argparse, os, re, subprocess, sys, sysconfig, time
from pathlib import Path

VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
LOCK = r"D:\llm-modelle\gufo\.build-lock"

def extract(text, name):
    i = text.index(name)
    i = text.rfind("\n", 0, i) + 1
    j = text.index("{", i)
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{": depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0: return text[i:k + 1]
    raise RuntimeError(name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kdir = src / "custom_rasterizer" / "lib" / "custom_rasterizer_kernel"
    h = (kdir / "rasterizer.h").read_text(encoding="utf-8")
    c = (kdir / "rasterizer.cpp").read_text(encoding="utf-8")
    parts = ["#include <algorithm>\n#include <cstdint>\n#define INT64 unsigned long long\n#define MAXINT 2147483647\n"]
    for n in ["inline float calculateSignedArea2", "inline void calculateBarycentricCoordinate", "inline bool isBarycentricCoordInBounds"]:
        parts.append(extract(h, n).replace("__host__ __device__", "").replace("__host__", "").replace("__device__", ""))
    for n in ["void rasterizeTriangleCPU", "void barycentricFromImgcoordCPU", "void rasterizeImagecoordsKernelCPU"]:
        parts.append(extract(c, n))
    parts.append(r'''
extern "C" __declspec(dllexport) void cr_rasterize(float* V, int* F, int num_vertices, int num_faces, int width,
                                                   int height, float occlusion_truncation, int* findices, float* bary) {
    INT64 maxint = (INT64)MAXINT * (INT64)MAXINT + (MAXINT - 1);
    INT64* z = new INT64[(size_t)width * height];
    for (size_t i = 0; i < (size_t)width * height; ++i) z[i] = maxint;
    for (int i = 0; i < num_faces; ++i)
        rasterizeImagecoordsKernelCPU(V, F, 0, z, occlusion_truncation, width, height, num_vertices, num_faces, i);
    for (int i = 0; i < width * height; ++i)
        barycentricFromImgcoordCPU(V, F, findices, z, width, height, num_vertices, num_faces, bary, i);
    delete[] z;
}
''')
    (out / "cr_cpu.cpp").write_text("\n".join(parts), encoding="utf-8")
    import pybind11
    py_inc = sysconfig.get_paths()["include"]
    py_lib = str(Path(sys.base_prefix) / "libs")
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".pyd"
    cmd = out / "build.cmd"
    cmd.write_text("\r\n".join([
        "@echo off", f'call "{VCVARS}" >nul', f'cd /d "{out}"',
        'cl /nologo /O2 /EHsc /LD cr_cpu.cpp /Fe:cr_cpu.dll || exit /b 1',
        f'cl /nologo /O2 /EHsc /LD /I"{pybind11.get_include()}" /I"{py_inc}" "{src / "DifferentiableRenderer" / "mesh_inpaint_processor.cpp"}" /Fe:mesh_inpaint_processor{ext} /link /LIBPATH:"{py_lib}" || exit /b 1',
        "exit /b 0"]), encoding="utf-8")
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"hy3dpaint-ref-ext {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}\r\n".encode()); os.close(fd)
            break
        except FileExistsError:
            print("build lock busy, waiting 60 s"); time.sleep(60)
    try:
        r = subprocess.run(["cmd.exe", "/c", str(cmd)], capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-2000:])
        sys.exit(r.returncode)
    finally:
        os.remove(LOCK)

if __name__ == "__main__":
    main()

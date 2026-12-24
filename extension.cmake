# gufo3d: image -> 3D mesh (TripoSG, TRELLIS.2, Hunyuan3D-2.1 shape), mesh refinement (Hi3D, Direct3D-V3)
# and print preparation (watertight single body, STL / print GLB) as a gufo library extension.
#
# Library kind: gufo's extension API has no 3D capability yet ("extensions cannot invent kinds"),
# so this extension provides the model libraries and their CPU tests; the HTTP service
# (`gufo serve objekt`, POST /v1/3d/generations) lives in the host and links these targets
# (see host/README.md). Sources keep their gufo-studio-windows paths (src/models/..., src/core/mesh)
# under this repository's root, which gufo puts first on the include path.
#
# Stage 1 (this file): the CPU libraries, the stub runners for builds without HIP and the CPU tests.
# The HIP runners (DINOv2/v3, DiT, VAE, sparse decoders on the Qwen-Image BF16 runtime; Hi3D on
# HIP + rocBLAS/hipBLASLt) follow once the Qwen-Image runtime is vendored (host/README.md).
# Written with AI assistance (Claude Code).

find_package(OpenMP)
# zlib compresses the PNG textures when the host has it (gufo-studio-windows); upstream gufo has
# none, then png.cpp writes stored deflate blocks.
find_package(ZLIB QUIET)

function(gufo3d_use_openmp target)
  if(NOT TARGET ${target} OR NOT OpenMP_CXX_FOUND)
    return()
  endif()
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/clang:-fopenmp>)
  elseif(MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/openmp>)
  else()
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
  endif()
  target_link_libraries(${target} PRIVATE ${OpenMP_CXX_LIBRARIES})
endfunction()

# Consumers (the host's objekt service, the tests) include "src/models/..." from this root.
function(gufo3d_public_root target)
  if(TARGET ${target})
    target_include_directories(${target} PUBLIC "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  endif()
endfunction()

# xatlas (MIT, third_party/xatlas): UV unwrap for TRELLIS.2 texture baking; vendored file, no warnings.
gufo_extension_target(
  NAME gufo3d_xatlas
  SOURCES third_party/xatlas/xatlas.cpp
)
if(TARGET gufo3d_xatlas)
  target_include_directories(gufo3d_xatlas PUBLIC "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/third_party/xatlas>")
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(gufo3d_xatlas PRIVATE /W0)
  else()
    target_compile_options(gufo3d_xatlas PRIVATE -w)
  endif()
endif()

# Print-ready meshes (voxel closing, marching cubes, snap onto the surface, Taubin, colours,
# millimetre scale, STL / GLB) and the input alpha cleanup (detached islands). CPU only. TripoSG's
# marching cubes lives here so the generators and the print step share it.
gufo_extension_target(
  NAME gufo3d_mesh_print
  SOURCES
    src/core/mesh/print_ready.cpp
    src/core/image/alpha_islands.cpp
    src/models/triposg/marching_cubes.cpp
    src/models/triposg/marching_cubes_lewiner.cpp
    src/models/triposg/dual_marching_cubes.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    Threads::Threads
)
gufo3d_public_root(gufo3d_mesh_print)

# TripoSG CPU side: preprocessing, FP32 references (DINOv2-L, DiT, VAE), SDF grid, decimation,
# GLB writer, preview, and the safetensors reader (src/models/gufo3d/tensor_file.cpp).
gufo_extension_target(
  NAME gufo3d_triposg_cpu
  SOURCES
    src/models/gufo3d/tensor_file.cpp
    src/models/triposg/glb_writer.cpp
    src/models/triposg/preprocess.cpp
    src/models/triposg/dinov2_cpu.cpp
    src/models/triposg/dinov2_positions.cpp
    src/models/triposg/dit_cpu.cpp
    src/models/triposg/vae_cpu.cpp
    src/models/triposg/mesh_preview.cpp
    src/models/triposg/sdf_grid.cpp
    src/models/triposg/sdf_refine.cpp
    src/models/triposg/mesh_inner.cpp
    src/models/triposg/mesh_decimate.cpp
  LINK_LIBRARIES
    gufo3d_mesh_print
    gufo_ext_runtime
    gufo_ext_core
)
gufo3d_public_root(gufo3d_triposg_cpu)
gufo3d_use_openmp(gufo3d_triposg_cpu)

# TRELLIS.2 CPU side: sparse voxel engine, DINOv3, flow DiT, decoders, dual-grid mesh, texture
# baking, GLB writer, PNG.
gufo_extension_target(
  NAME gufo3d_trellis2_cpu
  SOURCES
    src/models/trellis2/texture_bake.cpp
    src/models/trellis2/sparse_conv_cpu.cpp
    src/models/trellis2/dinov3_cpu.cpp
    src/models/trellis2/preprocess.cpp
    src/models/trellis2/png.cpp
    src/models/trellis2/dit_cpu.cpp
    src/models/trellis2/ss_dec_cpu.cpp
    src/models/trellis2/sparse_dec_cpu.cpp
    src/models/trellis2/dual_grid_mesh.cpp
    src/models/trellis2/glb_writer.cpp
    src/models/trellis2/mesh_preview.cpp
    src/models/trellis2/mesh_post.cpp
    src/models/trellis2/remesh.cpp
  LINK_LIBRARIES
    gufo3d_triposg_cpu
    gufo3d_xatlas
    gufo_ext_runtime
)
gufo3d_public_root(gufo3d_trellis2_cpu)
if(TARGET gufo3d_trellis2_cpu AND ZLIB_FOUND)
  target_link_libraries(gufo3d_trellis2_cpu PRIVATE ZLIB::ZLIB)
  target_compile_definitions(gufo3d_trellis2_cpu PRIVATE GUFO3D_HAVE_ZLIB=1)
endif()
gufo3d_use_openmp(gufo3d_trellis2_cpu)

# Hi3D v1.0 mesh refiner CPU side (on the TRELLIS.2 sparse voxel engine).
gufo_extension_target(
  NAME gufo3d_hi3d_cpu
  SOURCES
    src/models/hi3d/ops_cpu.cpp
    src/models/hi3d/dit_cpu.cpp
    src/models/hi3d/decoder_cpu.cpp
    src/models/hi3d/encoder_cpu.cpp
    src/models/hi3d/mesh_extract.cpp
    src/models/hi3d/pipeline.cpp
    src/models/hi3d/voxelize.cpp
  LINK_LIBRARIES
    gufo3d_trellis2_cpu
    gufo_ext_runtime
)
gufo3d_public_root(gufo3d_hi3d_cpu)
gufo3d_use_openmp(gufo3d_hi3d_cpu)

# Hunyuan3D-2.1 shape CPU side (preprocessing, floater removal) on the TripoSG classes.
gufo_extension_target(
  NAME gufo3d_hunyuan3d_cpu
  SOURCES
    src/models/hunyuan3d/preprocess.cpp
    src/models/hunyuan3d/mesh_clean.cpp
  LINK_LIBRARIES
    gufo3d_triposg_cpu
    gufo_ext_runtime
)
gufo3d_public_root(gufo3d_hunyuan3d_cpu)

# Hunyuan3D-2mv (multi-view shape) CPU side: converted-file info, FP32 references of the DINOv2-giant
# view encoder and the Flux-like DiT; preprocessing and the VAE decoder come from hunyuan3d / triposg.
gufo_extension_target(
  NAME gufo3d_hunyuan3d_mv_cpu
  SOURCES
    src/models/hunyuan3d_mv/model_cpu.cpp
  LINK_LIBRARIES
    gufo3d_hunyuan3d_cpu
    gufo3d_triposg_cpu
    gufo_ext_runtime
)
gufo3d_public_root(gufo3d_hunyuan3d_mv_cpu)
gufo3d_use_openmp(gufo3d_hunyuan3d_mv_cpu)

# Direct3D-V3 CPU side: stage configs, voxelisation into 8^3 SDF patches, window partitions,
# RoPE tables, sparse marching cubes, hole filling, image preprocessing and the cascade.
gufo_extension_target(
  NAME gufo3d_direct3d_v3_cpu
  SOURCES
    src/models/direct3d_v3/config.cpp
    src/models/direct3d_v3/geometry.cpp
    src/models/direct3d_v3/preprocess.cpp
    src/models/direct3d_v3/pipeline.cpp
    src/models/direct3d_v3/runner_common.cpp
  LINK_LIBRARIES
    gufo3d_trellis2_cpu
    gufo_ext_runtime
    gufo_ext_core
)
gufo3d_public_root(gufo3d_direct3d_v3_cpu)
gufo3d_use_openmp(gufo3d_direct3d_v3_cpu)

# UniRig (automatic rigging) CPU side: GLB in/out with armature and skin, mesh preparation, samplers,
# FPS, voxel skin prior (voxelisation + Dijkstra), PTv3 grid / serialisation / neighbour tables, the
# skeleton tokenizer with HF-style beam sampling, reskin and the pipeline over the network interfaces.
gufo_extension_target(
  NAME gufo3d_unirig_cpu
  SOURCES
    src/models/unirig/prep.cpp
    src/models/unirig/skeleton.cpp
    src/models/unirig/skeleton_check.cpp
    src/models/unirig/glb_rig.cpp
    src/models/unirig/head_region.cpp
    src/models/unirig/pipeline.cpp
    src/models/unirig/runner_common.cpp
  LINK_LIBRARIES
    gufo3d_triposg_cpu
    gufo_ext_runtime
    gufo_ext_core
)
gufo3d_public_root(gufo3d_unirig_cpu)
gufo3d_use_openmp(gufo3d_unirig_cpu)

# Hunyuan3D-2.1 Paint CPU side: UV unwrap (xatlas), the MeshRender port (rasteriser, normal / position
# maps, view selection, back projection, bake, vertex + Navier-Stokes inpaint), PIL / OpenCV ports, voxel
# indices and RoPE tables of the multiview attention.
gufo_extension_target(
  NAME gufo3d_hy3dpaint_cpu
  SOURCES
    src/models/hy3dpaint/image_ops.cpp
    src/models/hy3dpaint/render.cpp
    src/models/hy3dpaint/cv_ports.cpp
  LINK_LIBRARIES
    gufo3d_xatlas
    gufo_ext_runtime
)
gufo3d_public_root(gufo3d_hy3dpaint_cpu)
gufo3d_use_openmp(gufo3d_hy3dpaint_cpu)

# Server runners without a GPU: each CreateObjektRunner reports the missing HIP build.
gufo_extension_target(
  NAME gufo3d_runner_stubs
  SOURCES
    src/models/triposg/runner_stub.cpp
    src/models/trellis2/runner_stub.cpp
    src/models/hi3d/runner_stub.cpp
    src/models/hunyuan3d/runner_stub.cpp
    src/models/hunyuan3d_mv/runner_stub.cpp
    src/models/direct3d_v3/runner_stub.cpp
    src/models/unirig/runner_stub.cpp
    src/models/hy3dpaint/runner_stub.cpp
  LINK_LIBRARIES
    gufo3d_mesh_print
    gufo3d_direct3d_v3_cpu
    gufo3d_unirig_cpu
    gufo_ext_runtime
)
gufo3d_public_root(gufo3d_runner_stubs)

# CPU tests without weights (ctest -L gufo3d). The *_dump_test targets compare against PyTorch
# dumps (env HI3D_DUMP_DIR / HUNYUAN3D_DUMP_DIR ...), take minutes and up to ~3 GB RAM, so they
# are built only on request and not registered with ctest.
function(gufo3d_test name source library)
  gufo_extension_target(
    NAME ${name}
    SOURCES ${source}
    LINK_LIBRARIES ${library} gufo_ext_runtime gufo_ext_core
  )
  if(TARGET ${name})
    gufo3d_use_openmp(${name})
    string(REGEX REPLACE "^gufo3d_(.*)_test$" "\\1" short "${name}")
    if(NOT short MATCHES "_dump$")
      add_test(NAME gufo3d.${short} COMMAND ${name})
      set_tests_properties(gufo3d.${short} PROPERTIES LABELS "gufo3d;cpu" TIMEOUT 300)
    else()
      set_target_properties(${name} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
  endif()
endfunction()

gufo3d_test(gufo3d_mesh_print_ready_test tests/core/mesh_print_ready_test.cpp gufo3d_mesh_print)
gufo3d_test(gufo3d_alpha_islands_test tests/core/alpha_islands_test.cpp gufo3d_mesh_print)
# Broken and mutated GLB files against the readers (request input: gufo.mesh).
gufo3d_test(gufo3d_mesh_glb_malformed_test tests/core/glb_malformed_test.cpp "gufo3d_trellis2_cpu;gufo3d_mesh_print")
foreach(name marching_cubes glb_writer preprocess dinov2_cpu dinov2_positions dit_cpu vae_cpu sdf_grid thin_sheet)
  gufo3d_test(gufo3d_triposg_${name}_test tests/models/triposg/${name}_test.cpp gufo3d_triposg_cpu)
endforeach()
foreach(name sparse_conv scheduler flow_sampler cascade model_description dinov3_cpu dit_cpu ss_dec_cpu
             preprocess sparse_dec_cpu dual_grid_mesh glb_writer mesh_post texture_bake png remesh)
  gufo3d_test(gufo3d_trellis2_${name}_test tests/models/trellis2/${name}_test.cpp gufo3d_trellis2_cpu)
endforeach()
gufo3d_test(gufo3d_hi3d_cpu_test tests/models/hi3d/hi3d_cpu_test.cpp gufo3d_hi3d_cpu)
gufo3d_test(gufo3d_hi3d_dump_test tests/models/hi3d/hi3d_dump_test.cpp gufo3d_hi3d_cpu)
gufo3d_test(gufo3d_hunyuan3d_cpu_test tests/models/hunyuan3d/hunyuan3d_cpu_test.cpp gufo3d_hunyuan3d_cpu)
gufo3d_test(gufo3d_hunyuan3d_preprocess_test tests/models/hunyuan3d/hunyuan3d_preprocess_test.cpp gufo3d_hunyuan3d_cpu)
gufo3d_test(gufo3d_hunyuan3d_dump_test tests/models/hunyuan3d/hunyuan3d_dump_test.cpp gufo3d_hunyuan3d_cpu)
gufo3d_test(gufo3d_hunyuan3d_mv_cpu_test tests/models/hunyuan3d_mv/hunyuan3d_mv_cpu_test.cpp gufo3d_hunyuan3d_mv_cpu)
if(TARGET gufo3d_hunyuan3d_mv_cpu_test)
  target_compile_definitions(gufo3d_hunyuan3d_mv_cpu_test PRIVATE
    HY3DMV_TEST_DATA="${GUFO_EXTENSION_BUILD_ROOT}/tests/models/hunyuan3d_mv/data")
endif()
gufo3d_test(gufo3d_direct3d_v3_cpu_test tests/models/direct3d_v3/direct3d_v3_cpu_test.cpp gufo3d_direct3d_v3_cpu)
gufo3d_test(gufo3d_unirig_cpu_test tests/models/unirig/unirig_cpu_test.cpp gufo3d_unirig_cpu)
gufo3d_test(gufo3d_unirig_glb_malformed_test tests/models/unirig/glb_malformed_test.cpp gufo3d_unirig_cpu)
gufo3d_test(gufo3d_unirig_head_region_test tests/models/unirig/head_region_test.cpp gufo3d_unirig_cpu)
gufo3d_test(gufo3d_unirig_skeleton_check_test tests/models/unirig/skeleton_check_test.cpp gufo3d_unirig_cpu)
gufo3d_test(gufo3d_hy3dpaint_fill_test tests/models/hy3dpaint/fill_test.cpp gufo3d_hy3dpaint_cpu)

# ---------------------------------------------------------------------------------------------
# HIP. External extensions may not include gufo's private tree, so the Qwen-Image BF16 runtime
# the DiTs, VAE and sparse decoders run on is vendored from gufo-studio-windows (with its
# Weights::FromFiles, which upstream lacks) under src/models/gufo3d/qi, namespace gufo3d_qi.
gufo_extension_target(
  NAME gufo3d_qi_hip
  SOURCES
    src/models/gufo3d/qi/weights.cpp
    src/models/gufo3d/qi/lora.cpp
    src/models/gufo3d/qi/hip/blas.cpp
    src/models/gufo3d/qi/hip/memory.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    hip::host
    roc::hipblas
    roc::hipblaslt
)
if(TARGET gufo3d_qi_hip)
  gufo_extension_hip_sources(gufo3d_qi_hip
    SOURCES
      src/models/gufo3d/qi/hip/kernels.hip
      src/models/gufo3d/qi/hip/attention.hip
      src/models/gufo3d/qi/hip/dense.hip
      src/models/gufo3d/qi/hip/convolution.hip
  )
  if(WIN32)
    # DXGI reports dedicated and shared GPU memory for the memory check.
    target_link_libraries(gufo3d_qi_hip PRIVATE dxgi)
  endif()
  target_compile_definitions(gufo3d_qi_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo3d_qi_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>)
  set_source_files_properties(${GUFO_EXTENSION_BUILD_ROOT}/src/models/gufo3d/qi/hip/attention.hip PROPERTIES
    COMPILE_OPTIONS "-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
  gufo3d_public_root(gufo3d_qi_hip)
endif()

# One HIP model library: CXX sources, HIP sources, links, PUBLIC definition, HIP options.
function(gufo3d_hip_model name)
  cmake_parse_arguments(ARG "" "" "DEFINE;SOURCES;HIP_SOURCES;LINK_LIBRARIES;HIP_OPTIONS" ${ARGN})
  gufo_extension_target(NAME ${name} SOURCES ${ARG_SOURCES} LINK_LIBRARIES ${ARG_LINK_LIBRARIES})
  if(NOT TARGET ${name})
    return()
  endif()
  if(ARG_HIP_SOURCES)
    gufo_extension_hip_sources(${name} SOURCES ${ARG_HIP_SOURCES})
  endif()
  # PUBLIC, so every consumer (the host, the GPU tests) sees the HIP classes the headers guard.
  # gufo_extension_target links privately, so a library repeats the defines of the HIP models it uses.
  foreach(define IN LISTS ARG_DEFINE)
    target_compile_definitions(${name} PUBLIC ${define}=1)
  endforeach()
  target_compile_definitions(${name} PUBLIC ENGINE_ENABLE_HIP=1)
  # One generator expression per flag: gufo's include check splits lists before it reads them.
  foreach(option IN LISTS ARG_HIP_OPTIONS)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${option}>)
  endforeach()
  gufo3d_public_root(${name})
  gufo3d_use_openmp(${name})
endfunction()

gufo3d_hip_model(gufo3d_triposg
  DEFINE GUFO_TRIPOSG_HIP
  SOURCES src/models/triposg/pipeline.cpp src/models/triposg/runner.cpp
  HIP_SOURCES src/models/triposg/dinov2.hip src/models/triposg/dit.hip src/models/triposg/vae.hip
  LINK_LIBRARIES gufo3d_triposg_cpu gufo3d_qi_hip gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas
  HIP_OPTIONS -O3 -ffp-contract=off)
gufo3d_hip_model(gufo3d_trellis2
  DEFINE GUFO_TRELLIS2_HIP
  SOURCES src/models/trellis2/pipeline.cpp src/models/trellis2/runner.cpp
  HIP_SOURCES src/models/trellis2/dinov3.hip src/models/trellis2/dit.hip src/models/trellis2/ss_dec.hip
              src/models/trellis2/sparse_dec.hip
  LINK_LIBRARIES gufo3d_trellis2_cpu gufo3d_qi_hip gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas
  HIP_OPTIONS -O3 -ffp-contract=off)
gufo3d_hip_model(gufo3d_hi3d
  DEFINE GUFO_HI3D_HIP
  SOURCES src/models/hi3d/runner.cpp
  HIP_SOURCES src/models/hi3d/hip_ops.hip src/models/hi3d/encoder_hip.hip src/models/hi3d/dit_hip.hip
              src/models/hi3d/decoder_hip.hip
  LINK_LIBRARIES gufo3d_hi3d_cpu gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas roc::hipblaslt
  HIP_OPTIONS -O3)
gufo3d_hip_model(gufo3d_direct3d_v3
  DEFINE GUFO_DIRECT3D_V3_HIP GUFO_HI3D_HIP
  SOURCES src/models/direct3d_v3/runner.cpp
  HIP_SOURCES src/models/direct3d_v3/ops.hip src/models/direct3d_v3/dino.hip src/models/direct3d_v3/dit.hip
  LINK_LIBRARIES gufo3d_direct3d_v3_cpu gufo3d_hi3d gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas roc::hipblaslt
  HIP_OPTIONS -O3)
gufo3d_hip_model(gufo3d_unirig
  DEFINE GUFO_UNIRIG_HIP GUFO_HI3D_HIP
  SOURCES src/models/unirig/runner.cpp
  HIP_SOURCES src/models/unirig/net.hip
  LINK_LIBRARIES gufo3d_unirig_cpu gufo3d_hi3d gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas roc::hipblaslt
  HIP_OPTIONS -O3)
gufo3d_hip_model(gufo3d_hy3dpaint
  DEFINE GUFO_HY3DPAINT_HIP GUFO_HI3D_HIP
  SOURCES src/models/hy3dpaint/weights.cpp src/models/hy3dpaint/vae.cpp src/models/hy3dpaint/unet.cpp
          src/models/hy3dpaint/dino.cpp src/models/hy3dpaint/esrgan.cpp src/models/hy3dpaint/pipeline.cpp
          src/models/hy3dpaint/runner.cpp
  HIP_SOURCES src/models/hy3dpaint/ops.hip
  LINK_LIBRARIES gufo3d_hy3dpaint_cpu gufo3d_hi3d gufo3d_unirig_cpu gufo3d_trellis2_cpu gufo3d_triposg_cpu gufo_ext_runtime
                 gufo_ext_hip hip::host roc::rocblas roc::hipblaslt
  HIP_OPTIONS -O3)
gufo3d_hip_model(gufo3d_hunyuan3d
  DEFINE GUFO_HUNYUAN3D_HIP GUFO_TRIPOSG_HIP
  SOURCES src/models/hunyuan3d/pipeline.cpp src/models/hunyuan3d/runner.cpp
  LINK_LIBRARIES gufo3d_hunyuan3d_cpu gufo3d_triposg gufo_ext_runtime gufo_ext_hip hip::host)
gufo3d_hip_model(gufo3d_hunyuan3d_mv
  DEFINE GUFO_HUNYUAN3D_MV_HIP GUFO_TRIPOSG_HIP
  SOURCES src/models/hunyuan3d_mv/pipeline.cpp src/models/hunyuan3d_mv/runner.cpp
  HIP_SOURCES src/models/hunyuan3d_mv/networks.hip
  LINK_LIBRARIES gufo3d_hunyuan3d_mv_cpu gufo3d_hunyuan3d_cpu gufo3d_triposg gufo3d_qi_hip gufo_ext_runtime gufo_ext_hip hip::host
  HIP_OPTIONS -O3 -ffp-contract=off)

# object_generation providers (Gufo's experimental 3D capability, `gufo serve object-generation`,
# POST /v1/3d/generations). gufo3d_provider is the registration target: probes, request checks,
# the result encoding and the print step, all CPU. gufo3d_provider_hip adds the runner factories.
gufo_extension_target(
  NAME gufo3d_provider
  SOURCES
    src/provider/object_runner.cpp
    src/provider/probe.cpp
    src/provider/extension.cpp
  LINK_LIBRARIES
    gufo3d_mesh_print
    gufo_ext_runtime
    gufo_ext_core
)
gufo3d_public_root(gufo3d_provider)

gufo_extension_target(
  NAME gufo3d_provider_hip
  SOURCES src/provider/provider_hip.cpp
  LINK_LIBRARIES gufo3d_provider gufo3d_triposg gufo3d_trellis2 gufo3d_hunyuan3d gufo3d_hunyuan3d_mv gufo3d_hi3d gufo3d_direct3d_v3
                 gufo3d_unirig gufo3d_hy3dpaint gufo_ext_runtime gufo_ext_hip hip::host
)
if(TARGET gufo3d_provider_hip)
  target_compile_definitions(gufo3d_provider_hip PRIVATE ENGINE_ENABLE_HIP=1)
  gufo3d_public_root(gufo3d_provider_hip)
endif()

gufo3d_test(gufo3d_provider_object_runner_test tests/provider/object_runner_test.cpp gufo3d_provider)
gufo3d_test(gufo3d_provider_probe_test tests/provider/probe_test.cpp gufo3d_provider)

# GPU checks (weights, minutes of GPU): built on request, run in a GPU pause
# (gpu/pause-gpu-test.ps1). Not registered with ctest.
foreach(pair "gufo3d_hi3d_gpu_test;tests/models/hi3d/hi3d_gpu_test.cpp;gufo3d_hi3d"
             "gufo3d_hunyuan3d_gpu_test;tests/models/hunyuan3d/hunyuan3d_gpu_test.cpp;gufo3d_hunyuan3d"
             "gufo3d_hunyuan3d_mv_gpu_test;tests/models/hunyuan3d_mv/hunyuan3d_mv_gpu_test.cpp;gufo3d_hunyuan3d_mv"
             "gufo3d_direct3d_v3_gpu_test;tests/models/direct3d_v3/direct3d_v3_gpu_test.cpp;gufo3d_direct3d_v3"
             "gufo3d_unirig_gpu_test;tests/models/unirig/unirig_gpu_test.cpp;gufo3d_unirig"
             "gufo3d_hy3dpaint_gpu_test;tests/models/hy3dpaint/hy3dpaint_gpu_test.cpp;gufo3d_hy3dpaint")
  list(GET pair 0 name)
  list(GET pair 1 source)
  list(GET pair 2 library)
  gufo_extension_target(NAME ${name} SOURCES ${source}
    LINK_LIBRARIES ${library} gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host)
  if(TARGET ${name})
    set_target_properties(${name} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    gufo3d_use_openmp(${name})
    if(COMMAND gufo_stage_hip_runtime)
      gufo_stage_hip_runtime(${name})
    endif()
  endif()
endforeach()

if(TARGET gufo3d_hunyuan3d_mv_gpu_test)
  target_compile_definitions(gufo3d_hunyuan3d_mv_gpu_test PRIVATE
    HY3DMV_TEST_DATA="${GUFO_EXTENSION_BUILD_ROOT}/tests/models/hunyuan3d_mv/data")
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/gufo3d)
install(DIRECTORY "${GUFO_EXTENSION_BUILD_ROOT}/licenses/"
  DESTINATION share/licenses/gufo/extensions/gufo3d/licenses)

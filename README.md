# Explicit-GPUMPM-Ductile-Fracture-HKM

DESCRIPTION
===========

This project is the source code of the paper: [A Novel Plastic Phase-Field Method for Ductile Fracture with GPU Optimization](https://doi.org/10.1111/cgf.14130)

This is an optimized GPU MPM framework designed for fracture simulation, featuring a clean codebase without unnecessary contents. This framework greatly aids in the development of GPU MPM applications.

Source code contributor: [Kemeng Huang](https://kemenghuang.github.io)

**Note: this software is released under the MPLv2.0 license. For commercial use, please email authors for negotiation.**

## Features

- Explicit MPM on GPU (CUDA) with APIC transfer
- von Mises plasticity + phase-field ductile fracture (the paper model), plus fixed-corotated / StK variants selectable at compile time
- Sparse paged background grid (hash-table page management, particle re-sorting each step)
- Preconditioned conjugate-gradient solver for the phase-field equation
- CUDA-OpenGL interoperable VBOs with VAO/GLSL point-sprite rendering
- Pure headless build that excludes all rendering sources and graphics dependencies

## Code Structure

```
GPU_MPM/
├── app/          shared benchmark/diagnostics and the headless entry point
├── core/         configuration (Setting.h), MPMSimulator, Model/Material/Particles
├── grid/         sparse paged grid: SPGrid, SPGridMask, DomainTransformer
├── kernels/      CUDA kernels: time integrators, P2G/G2P, particle & transformer
│                 kernels, prefix sums, phase-field CG solver
├── math/         QR-SVD (Givens rotations)
├── io/           OBJ / SDF sampling
├── render/       CUDA-OpenGL buffers, GLSL particle renderer, GLUT window/input
└── third_party/  lodepng
```

Build-time configuration (precision, grid resolution, scene, fracture model, physics
constants) is centralized in `GPU_MPM/core/Setting.h`.

## Build Modes

| CMake option | Result |
| --- | --- |
| `-DGMPM_HEADLESS=OFF` | CUDA-OpenGL GUI. CUDA maps registered position/color VBOs, updates them device-to-device, and OpenGL renders them through VAO + GLSL. |
| `-DGMPM_HEADLESS=ON` | Pure simulation/benchmark executable. Render sources, lodepng, particle color storage, OpenGL, GLEW and FreeGLUT are excluded from compilation and linking. |

CUDA-OpenGL interoperability does not replace OpenGL: CUDA produces VBO data, while
OpenGL still owns the context, shaders and draw calls. It does not require a separate
"CUDA-GL" library; `cuda_gl_interop.h` and the CUDA runtime are sufficient. The project
uses system OpenGL directly and does not use GLU.

## Requirements

Hardware requirements: NVIDIA GPU

Support platforms: Windows, Linux

## Dependencies

| Name | Version | Usage | Required by |
| --- | --- | --- | --- |
| CUDA | >= 11.0 | GPU compute and CUDA-OpenGL interop API | All modes |
| Eigen3 | 3.4.0 | QR-SVD math | All modes |
| OpenGL | System | Context, shader and draw calls | GUI only |
| FreeGLUT | 3.4.0 | Window and input | GUI only |
| GLEW | 2.2.0 | Modern OpenGL function loading | GUI only |
| lodepng | Bundled | Point-sprite PNG decoding | GUI only |

### Linux

```bash
# Headless: no OpenGL packages required.
sudo apt install libeigen3-dev
cmake -B build-headless -DGMPM_HEADLESS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-headless -j
./build-headless/gmpm --benchmark 500

# GUI: install graphics packages as well.
sudo apt install libglew-dev freeglut3-dev
cmake -B build-gui -DGMPM_HEADLESS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-gui -j
./build-gui/gmpm
```

### Windows

We use [vcpkg](https://github.com/microsoft/vcpkg) to manage dependencies and CMake to
build. Set `CMAKE_TOOLCHAIN_FILE` to
`(YOUR_VCPKG_PARENT_FOLDER)/vcpkg/scripts/buildsystems/vcpkg.cmake`, or pass it directly.

```bat
:: GUI dependencies and build
vcpkg install eigen3 freeglut glew
cmake -B build-gui -S . -DGMPM_HEADLESS=OFF -DCUDA_ARCHITECTURES=120
cmake --build build-gui --config Release --parallel 8
build-gui\Release\gmpm.exe

:: Headless needs Eigen only; OpenGL packages are not searched or linked.
vcpkg install eigen3
cmake -B build-headless -S . -DGMPM_HEADLESS=ON -DCUDA_ARCHITECTURES=120
cmake --build build-headless --config Release --parallel 8
build-headless\Release\gmpm.exe --benchmark 500
```

`CUDA_ARCHITECTURES=120` targets RTX 50-series GPUs; omit it to use the project default
SM86, or set the architecture appropriate for the target GPU.

## Run

- Scene / precision / fracture model / physics constants: edit `GPU_MPM/core/Setting.h` and rebuild. Scenes: `typem = 0` tube drop, `1` two-dragons collision.
- Controls: `Space` pause/resume, `w/s/a/d/q/e` camera, left-mouse drag to rotate,
  `Escape` to close.
- GUI executable: run without arguments. Rendering starts paused; press `Space`.
- Headless executable: with no arguments it runs 500 benchmark steps.
- `--benchmark N` or `--steps N`: run exactly `N` steps and report timings/checksums.
- `--diagnose N`: additionally validate particle buffers and two-dragon collision
  separation/relative velocity. GUI builds also validate render-color coupling.

## Documentation

Developer/agent handover docs live in [`agent_docs/`](agent_docs/README.md)
(architecture, data layout, build details, conventions, known issues); see also
[`AGENTS.md`](AGENTS.md) for a quick overview.

## BibTex

Please cite the following paper if it helps.

```
@article{ZhaoAndHuang,
  author       = {Zipeng Zhao and
                  Kemeng Huang and
                  Chen Li and
                  Changbo Wang and
                  Hong Qin},
  title        = {A Novel Plastic Phase-Field Method for Ductile Fracture with {GPU}
                  Optimization},
  journal      = {Comput. Graph. Forum},
  volume       = {39},
  number       = {7},
  pages        = {105--117},
  year         = {2020},
  url          = {https://doi.org/10.1111/cgf.14130}
}
```

EXTERNAL CREDITS
================

This work refers to the code from the following open-source repositories:

zpc https://github.com/KemengHuang/zpc

GPUMPM https://github.com/kuiwuchn/GPUMPM

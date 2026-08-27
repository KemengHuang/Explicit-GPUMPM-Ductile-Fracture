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
- Fixed-pipeline OpenGL point-sprite visualization (freeglut + GLEW)

## Code Structure

```
GPU_MPM/
├── core/         configuration (Setting.h), MPMSimulator, Model/Material/Particles
├── grid/         sparse paged grid: SPGrid, SPGridMask, DomainTransformer
├── kernels/      CUDA kernels: time integrators, P2G/G2P, particle & transformer
│                 kernels, prefix sums, phase-field CG solver
├── math/         QR-SVD (Givens rotations)
├── io/           OBJ / SDF sampling
├── render/       GLUT main loop and texture utilities
└── third_party/  lodepng
```

Build-time configuration (precision, grid resolution, scene, fracture model, physics
constants) is centralized in `GPU_MPM/core/Setting.h`.

## Requirements

Hardware requirements: Nvidia GPUs

Support platforms: Windows, Linux

## Dependencies

| Name     | Version | Usage            | Import         |
| -------- | ------- | ---------------- | -------------- |
| cuda     | >= 11.0 | GPU programming  | system install |
| eigen3   | 3.4.0   | matrix SVD       | package        |
| freeglut | 3.4.0   | visualization    | package        |
| glew     | 2.2.0   | visualization    | package        |

### Linux

```bash
sudo apt install libglew-dev freeglut3-dev libeigen3-dev
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Windows

We use [vcpkg](https://github.com/microsoft/vcpkg) to manage the libraries and CMake to build. The simplest way to let CMake detect vcpkg is to set the system environment variable `CMAKE_TOOLCHAIN_FILE` to `(YOUR_VCPKG_PARENT_FOLDER)/vcpkg/scripts/buildsystems/vcpkg.cmake`

```shell
vcpkg install eigen3 freeglut glew
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 8
```

## Run

- Scene / precision / fracture model / physics constants: edit `GPU_MPM/core/Setting.h` and rebuild. Scenes: `typem = 0` tube drop, `1` two-dragons collision.
- Controls: `Space` pause/resume, `w/s/a/d/q/e` camera, arrow keys & `PageUp/PageDown` light, left-mouse drag to rotate.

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

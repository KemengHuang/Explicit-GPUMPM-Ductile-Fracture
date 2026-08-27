# Build and Run

## Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| CUDA | >= 11.0 (12.4 on the dev machine) | GPU compute (thrust ships with it, header-only) |
| Eigen3 | 3.4.0 | QR-SVD in `math/givens.hpp` |
| freeglut | 3.4.0 | window/input |
| GLEW | 2.2.0 | OpenGL extensions |
| OpenGL | system | rendering |

cublas/cusolver/cusparse/cufft are **not** needed (CMake no longer links them).

## Windows (vcpkg)

```bat
vcpkg install eigen3 freeglut glew
set CMAKE_TOOLCHAIN_FILE=<vcpkg>\scripts\buildsystems\vcpkg.cmake   :: or pass it to cmake
```

The dev machine has **Visual Studio 2022 Community + CUDA 12.4** (a fully supported
combination), so the default generator just works:

```bat
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 8
```

Output: `build/Release/gmpm.exe`. CUDA architecture defaults to SM86; override with
e.g. `-DCUDA_ARCHITECTURES=89`.

<details>
<summary>Note: VS 2026 + CUDA 12.4 incompatibility (archived, no longer applies)</summary>

If VS 2026 is installed, CMake prefers it by default and configure fails, because
CUDA 12.4 does not support it (nvcc rejects MSVC >= 14.50 and no CUDA toolset is
registered in VS 2026). Options: uninstall the VS 2026 BuildTools; or configure with
`-G "Visual Studio 17 2022"`; or use Ninja from a vcvars environment with
`-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler"`.
</details>

## Linux

```bash
sudo apt install libglew-dev freeglut3-dev libeigen3-dev
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

## Run configuration (all compile-time; rebuild after changes)

All in `GPU_MPM/core/Setting.h`:

| Option | Current | Meaning |
|---|---|---|
| `DOUBLE_PRECISION` | off | define for `T=double`; **MEMOFFSET follows automatically, never edit it by hand** |
| `rateSize` | 2 | grid resolution factor (N = 128.rateSize = 256) |
| `typem` | 1 | scene: 0 = tube drop (`Assets/sample/tube_100.obj`), 1 = two dragons collide (`two_dragons.sdf`) |
| `Energy_Model` | 2 | 0 no fracture / 1 StK fracture / 2 von Mises plasticity + phase-field fracture (paper model) |
| `gravity_y` / `boundary_thickness` | -10 / 4 | gravitational acceleration / sticky boundary layer in cells |
| `cg_max_iterations` / `cg_tolerance` | 100 / 1e-3 | phase-field CG (tolerance is relative to the initial residual norm) |
| `cfl_coefficient` | 0.3 | dt = min(1e-4, cfl.dx/maxVel) |
| `MEMORY_SCALE` | 0.3 | sparse page pool = dense grid x 0.3 |
| `pretype_threshold` | 2500000 | above this particle count thrust scan is used instead of the custom scan |

Material parameters (E, nu, density) are hardcoded per scene in `MPMSimulator::build()`;
fracture parameters (yield_stress=800 etc.) are named constants at the top of the
`applyVonMises` kernel (kernels/ExplicitTimeIntegrator.cu).

## Keyboard controls

- Space: pause/resume
- w/s/a/d/q/e: translate camera
- Arrow keys, PageUp/PageDown: move light
- Left-mouse drag: rotate view

The overlay shows FPS and three timings (cflTime / PreprocessTime / SimulationTime).

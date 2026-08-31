# Build and Run

## Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| CUDA | >= 11.0 (13.2 on the latest verified dev machine) | GPU compute (thrust ships with it, header-only) |
| Eigen3 | 3.4.0 | QR-SVD in `math/givens.hpp` |
| freeglut | 3.4.0 | GUI window/input only |
| GLEW | 2.2.0 | GUI OpenGL extensions only |
| OpenGL | system | GUI context/shader/draw calls only; GLU is not used |

cublas/cusolver/cusparse/cufft are **not** needed (CMake no longer links them).
Headless mode requires only CUDA and Eigen; CMake does not search for the three graphics
dependencies in that mode.

## Windows (vcpkg)

```bat
vcpkg install eigen3 freeglut glew
set CMAKE_TOOLCHAIN_FILE=<vcpkg>\scripts\buildsystems\vcpkg.cmake   :: or pass it to cmake
```

Verified Windows configurations include **Visual Studio 2022 Build Tools (MSVC 19.44)**
and **Visual Studio 2026 (MSVC 19.51)** with CUDA 13.2. CUDA 13.x requires MSVC's
conforming preprocessor; CMake enables it automatically:

### CUDA-OpenGL GUI

```bat
cmake -B build-gui -S . -DGMPM_HEADLESS=OFF -DCUDA_ARCHITECTURES=120
cmake --build build-gui --config Release --parallel 8
```

The GUI allocates position/color VBOs once, registers them with CUDA, and updates them
with device-to-device copies. Particle drawing uses a VAO and GLSL shader; the removed
path copied positions/colors to CPU and called `glBufferData` every frame.

### Pure headless

```bat
cmake -B build-headless -S . -DGMPM_HEADLESS=ON -DCUDA_ARCHITECTURES=120
cmake --build build-headless --config Release --parallel 8
build-headless\Release\gmpm.exe --benchmark 500
```

For single-config Ninja, the executable is `build-headless\gmpm.exe`. With no arguments
the headless executable runs 500 benchmark steps. `--steps N` is an alias for
`--benchmark N`; `--diagnose N` adds internal-state and collision checks.

Use separate build directories when switching GUI/headless because the source and link
sets differ. CUDA architecture defaults to SM86; override with
e.g. `-DCUDA_ARCHITECTURES=120` for an RTX 50-series GPU. If the CUDA Visual Studio
toolset is not registered, configure with Ninja from a VS developer environment instead.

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
# GUI
sudo apt install libglew-dev freeglut3-dev libeigen3-dev
cmake -B build-gui -DGMPM_HEADLESS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-gui -j

# Headless (no GL packages required)
cmake -B build-headless -DGMPM_HEADLESS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-headless -j
```

## Run configuration (all compile-time; rebuild after changes)

All in `GPU_MPM/core/Setting.h`:

| Option | Current | Meaning |
|---|---|---|
| `DOUBLE_PRECISION` | on | define for `T=double`; **MEMOFFSET follows automatically, never edit it by hand** |
| `rateSize` | 1 | grid resolution factor (N = 128.rateSize = 128) |
| `typem` | 1 | scene: 0 = tube drop (`Assets/sample/tube_100.obj`), 1 = two dragons collide (`two_dragons.sdf`) |
| `Energy_Model` | 2 | 0 no fracture / 1 StK fracture / 2 von Mises plasticity + phase-field fracture (paper model) |
| `gravity_y` / `boundary_thickness` | -10 / 4 | gravitational acceleration / sticky boundary layer in cells |
| `cg_max_iterations` / `cg_tolerance` | 10000 / 1e-3 | phase-field CG (tolerance is relative to the initial residual norm) |
| `cfl_coefficient` | 0.3 | dt = min(1e-4, cfl.dx/maxVel) |
| `MEMORY_SCALE` | 0.3 | sparse page pool = dense grid x 0.3 |
| `pretype_threshold` | 2500000 | above this particle count thrust scan is used instead of the custom scan |

Material parameters (E, nu, density) are hardcoded per scene in `MPMSimulator::build()`;
fracture parameters (yield_stress=800 etc.) are named constants at the top of the
`applyVonMises` kernel (kernels/ExplicitTimeIntegrator.cu).

## Keyboard controls

- Space: pause/resume
- w/s/a/d/q/e: translate camera
- Left-mouse drag: rotate view
- Escape: close the window

The window title shows FPS, precision, and CFL/preprocess/simulation timings.

## Benchmark and diagnostics

Both executables accept benchmark commands without creating a GLUT window:

```bat
build-headless\Release\gmpm.exe --benchmark 500
```

It reports per-step CFL/preprocess/simulation/wall times, CG iterations, and
order-independent position checksums. This is the preferred path for profiling and
regression checks.

Use `--diagnose` instead of `--benchmark` to additionally report finite-value counts,
min/max/checksums for phase/F/B/history/volume/velocity, plus phase-position and render
color coupling checks. For the two-dragon scene it also reports each original dragon's
mean Z position/velocity, separation, and relative velocity so collision rebound can be
verified without relying on a rendered frame.

### Switching float/double safely

`T` changes the ABI of nearly every source file. CMake watches `Setting.h`, records the
selected precision in every compile command, and therefore rebuilds all C++ and CUDA
translation units when `DOUBLE_PRECISION` changes. Startup prints the actual compiled
mode (`Scalar precision: float (32 bit)` or `double (64 bit)`). Build directories created
before this mechanism was added should be cleaned once before reuse.

### Device-math portability note

Do not replace the explicit sign branch in `QRSVD.hpp::wilkinson_shift` with
`std::copysign` without checking device compilation. Under MSVC 19.51 the float overload
dispatches to host-only `__copysignf`, while the double overload resolves through CUDA's
device builtin. This previously made only float collisions stick or become NaN. Also
avoid shifts by the integer bit width (for example `uint32 << 32` at warp lane 31), even
when a later expression appears to mask the result.

For the current two-dragon regression:

```bat
winbuild\Release\gmpm.exe --diagnose 3000
```

`COLLISION ... relative_vz=` should be positive (approximately `+1.761`), indicating
that the dragons have reversed direction and rebounded.

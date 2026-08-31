# AGENTS.md

GPU MPM ductile fracture simulation (research paper implementation, MPL-2.0). CUDA + C++17 + CMake, optional CUDA-OpenGL visualization.

## Quick facts

- Entry points: GUI `GPU_MPM/render/gl_main.cpp`; headless `GPU_MPM/app/headless_main.cpp`. Both drive `MPMSimulator` (`core/Simulator.*`).
- Per-step flow: `ExplicitTimeIntegrator::integrate()` (`kernels/ExplicitTimeIntegrator.cu`).
- All compile-time configuration lives in `GPU_MPM/core/Setting.h` (precision / grid / scene `typem` / model `Energy_Model` / physics constants).
- Current config: `T=double` (`DOUBLE_PRECISION` defined), N=128 grid, APIC transfer, von Mises plasticity + phase-field fracture (Energy_Model=2).

## Detailed docs (read the relevant one BEFORE touching code)

The `agent_docs/` directory:

- `architecture.md` — module/class map, per-step pipeline, kernel launch configuration conventions
- `data-layout.md` — **read before touching particle attributes / grid channels / the hash table**
- `build-and-run.md` — dependencies and build commands, scene switching, keyboard controls
- `conventions.md` — naming/encoding (UTF-8)/init-order hard constraints
- `known-issues.md` — suspected bugs (do NOT change physics formulas on your own), removed features, performance opportunities

## Build (Windows dev machine, VS 2022/2026 + CUDA 13.2)

```bat
cmake -B build-gui -S . -DGMPM_HEADLESS=OFF
cmake --build build-gui --config Release --parallel 8

cmake -B build-headless -S . -DGMPM_HEADLESS=ON
cmake --build build-headless --config Release --parallel 8
```

Headless mode must not compile or link render/lodepng/OpenGL/GLUT/GLEW code.

## Hard rules

- **Never change the numeric values of physics formulas**; record suspected formula issues in `agent_docs/known-issues.md` and confirm with the author.
- All source files are UTF-8; `kernal` is a purged misspelling — always write `kernel`.
- Initialization order and per-step execution order are hard constraints; see `conventions.md`.

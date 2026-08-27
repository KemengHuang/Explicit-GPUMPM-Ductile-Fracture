# AGENTS.md

GPU MPM ductile fracture simulation (research paper implementation, MPL-2.0). CUDA + C++17 + CMake, GLUT visualization.

## Quick facts

- Entry point: `GPU_MPM/render/gl_main.cpp` (GLUT main) -> global `MPMSimulator` (`core/Simulator.*`).
- Per-step flow: `ExplicitTimeIntegrator::integrate()` (`kernels/ExplicitTimeIntegrator.cu`).
- All compile-time configuration lives in `GPU_MPM/core/Setting.h` (precision / grid / scene `typem` / model `Energy_Model` / physics constants).
- Current config: `T=double` (float by undefining `DOUBLE_PRECISION`), N=256 grid, APIC transfer, von Mises plasticity + phase-field fracture (Energy_Model=2).

## Detailed docs (read the relevant one BEFORE touching code)

The `agent_docs/` directory:

- `architecture.md` — module/class map, per-step pipeline, kernel launch configuration conventions
- `data-layout.md` — **read before touching particle attributes / grid channels / the hash table**
- `build-and-run.md` — dependencies and build commands, scene switching, keyboard controls
- `conventions.md` — naming/encoding (UTF-8)/init-order hard constraints
- `known-issues.md` — suspected bugs (do NOT change physics formulas on your own), removed features, performance opportunities

## Build (Windows dev machine, VS 2022 + CUDA 12.4)

```bat
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 8
```

Output: `build/Release/gmpm.exe`. Linux: `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.

## Hard rules

- **Never change the numeric values of physics formulas**; record suspected formula issues in `agent_docs/known-issues.md` and confirm with the author.
- All source files are UTF-8; `kernal` is a purged misspelling — always write `kernel`.
- Initialization order and per-step execution order are hard constraints; see `conventions.md`.

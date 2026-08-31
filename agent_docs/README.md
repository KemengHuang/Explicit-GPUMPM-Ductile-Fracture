# Agent Documentation Index — Explicit-GPUMPM-Ductile-Fracture

This directory gives AI agents / developers taking over this project an accurate mental
model with minimal effort. **Read the root `AGENTS.md` first, then the topic file you need.**

## One-liner

Official implementation of the paper
[A Novel Plastic Phase-Field Method for Ductile Fracture with GPU Optimization](https://doi.org/10.1111/cgf.14130):
explicit MPM (APIC transfer) + von Mises plasticity + phase-field fracture, fully on GPU
(CUDA), with a sparse paged background grid (SPGrid) and optional GLUT windowing around
CUDA-OpenGL VBO/GLSL particle rendering. A pure headless target excludes
all rendering sources and dependencies.

## Documents

| Document | Contents | When to read |
|---|---|---|
| [architecture.md](architecture.md) | Module layout, class map, per-step `integrate()` pipeline, kernel list and launch-config conventions | Before changing any flow/call relationship |
| [data-layout.md](data-layout.md) | Particle SoA arrays, SPGrid 15-channel semantics, morton key / hash table bit layout, `d_memTrunk` contract | Before touching particle attributes, grid channels, or the hash table (**easiest place to break things**) |
| [build-and-run.md](build-and-run.md) | Dependencies, Windows/Linux builds, scene/precision switching, keyboard controls | Before building, running, or adding scenes |
| [conventions.md](conventions.md) | Naming/encoding/kernel-organization rules, initialization-order hard constraints | Before writing any new code |
| [known-issues.md](known-issues.md) | Suspected bugs (awaiting author confirmation), git pointers to removed features, performance opportunities | Before debugging numerical anomalies or optimizing |

## Key facts

- Precision: current `T = double`; undefine `DOUBLE_PRECISION` in `core/Setting.h` for float. Grid `N=128`, `dx=1/N`.
- APIC is the only transfer scheme (FLIP/MLS/conflict-free variants were removed; see known-issues.md).
- Constitutive/fracture model is selected at compile time by the `Energy_Model` macro: 0 fixed-corotated no-fracture / 1 StK fracture / 2 von Mises plasticity + phase-field fracture (current: 2, the paper model).
- Scene is selected by `typem` (Setting.h): 0 tube drop / 1 two-dragons collision (current: 1). Requires recompilation.
- Phase field: an elliptic equation is solved on the grid every step (preconditioned CG, configurable cap currently 10000, relative tolerance 1e-3); kernels live in P2GKernel/ExplicitTimeIntegrator.
- **Never change the numeric values of physics formulas**; record suspected issues in known-issues.md and confirm with the author first.
- `-DGMPM_HEADLESS=ON` builds only simulation + benchmark/diagnostics; GUI mode uses
  CUDA-registered OpenGL VBOs and never copies particle attributes through host per frame.

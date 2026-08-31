# Architecture

## Directory layout

```
GPU_MPM/
├── app/          Shared Benchmark module + rendering-free headless_main.cpp
├── core/         Simulation core data structures and orchestration
│   ├── Setting.h        All compile-time constants (precision, grid, scene/model
│   │                    selection, physics constants, channel semantics)
│   ├── Simulator.*      MPMSimulator: top-level orchestrator, owns shared device resources
│   ├── Models.h         Model = Particles + Material bundle
│   ├── Materials.*      ElasticMaterial: Lame-parameter container (no constitutive code)
│   └── Particles.*      Particles: particle SoA container (kernels in kernels/ParticleKernel.cu)
├── grid/         Sparse background grid
│   ├── SPGrid.*         Page-pool memory, 15 channel pointers, active-page clear()
│   ├── SPGridMask.*     Morton bit-mask computation (hardcoded 4^3-cells/page convention)
│   └── Transformer.*    DomainTransformer: page topology / hash table / virtual-page mapping
│                        (kernels in kernels/TransformerKernel.cu)
├── kernels/      All CUDA kernels and the integration pipeline
│   ├── TimeIntegrator.cuh/.cu     MPMTimeIntegrator base class + grid-level kernels
│   │                              (updateGrid, collideWithGround, ...)
│   ├── ExplicitTimeIntegrator.cu  Explicit integrator: integrate() pipeline, constitutive
│   │                              kernels, phase-field CG solver
│   ├── P2GKernel.cu/.cuh          P2G_APIC, phaseFieldP2G_APIC,
│   │                              applyPhaseFieldOperator
│   ├── G2PKernel.cu/.cuh          G2P_APIC, matrixMatrixMultiplication
│   ├── ParticleKernel.cu          Particle sorting (hash/morton/counting sort), velocity
│   │                              reduction, ping-pong reordering
│   ├── TransformerKernel.cu       Page-boundary marking, hash-table build, adjacent-page
│   │                              supplement, virtual-page generation
│   ├── CudaKernelTools.cu/.cuh    Arbitrary-length int prefix sums (hand-written path
│   │                              used instead of thrust for small inputs)
│   └── cuda_tools.h               CUDA_SAFE_CALL etc.
├── math/         QRSVD.hpp / givens.hpp: 3x3 SVD via Givens rotations (namespace __GEIGEN__)
├── io/           LoadSample.*: OBJ vertex reader, SDF rejection sampling
├── render/       gl_main.cpp (GLUT/window + explicit MVP), CudaGlParticleBuffers
│                 (registered VBOs, VAO + GLSL particle shader), gl_texture.h
└── third_party/lodepng/    PNG decoder (GUI build only; third party, do not modify)
```

Note: several classes have member function *definitions* inside kernels/*.cu
(e.g. `Particles::sort_by_offsets` in ParticleKernel.cu, `DomainTransformer::establishHashmap`
in TransformerKernel.cu) because those members launch kernels. This host/device co-location
is an intentional project convention, not a mistake.

## Class map and ownership

```
gl_main.cpp (GUI) or app/headless_main.cpp
   └── MPMSimulator
        ├── owns shared device resources: d_keyTable/d_valTable (hash table),
        │   d_memTrunk (18n alternate F/B storage), d_masks
        ├── Model
        │    ├── Particles        (particle data; holds non-owning pointers to Simulator resources)
        │    └── ElasticMaterial  (lambda/mu/kappa/density/volume/parabolic_M parameters)
        ├── SPGrid                (page pool d_grid + 15 channel pointers + CG dense vectors)
        ├── DomainTransformer     (page topology; d_offsets aliases Particles::cell_id)
        └── ExplicitTimeIntegrator (constitutive/P2G/G2P/phase-field orchestration)
```

GUI-only ownership: `CudaGlParticleBuffers` owns two OpenGL VBOs, their CUDA graphics
resources, a VAO, and the GLSL point-sprite program. `Particles::d_color` exists only
when `GMPM_HEADLESS=0`.

Initialization order (`MPMSimulator::build()`, **must not be reordered**, see conventions.md):
`SPGridMask::Cal_Masks` -> `MallocDeviceMEM` (hash table/F-B alternate storage) -> `buildModel`
-> `buildGrid` -> `buildTransformer` -> `buildIntegrator`.

## Per-step pipeline (ExplicitTimeIntegrator::integrate, one or more substeps per frame)

```
1. trans->rebuild()                     particle sort by cell_id + page topology/hash rebuild
2. computeCellIndex()                   calcIndex: smallest node index per particle (int3)
3. computeForceCoefficient(model)       constitutive dispatch by Energy_Model:
                                        2 -> applyVonMises (SVD -> plastic return mapping
                                        -> phase-field degradation -> FP/stress contribution)
4. transferP2G(dt, ...)                 clear active compact pages + P2G_APIC (scatter mass/momentum/
                                        internal force/phase field to channels)
5. updateGrid(dt, ...)                  updateGrid_kernel: momentum->velocity, +gravity_y*dt,
                                        add internal force, normalize ch7 (guarded)
6. if Energy_Model != 0: phase-field CG phaseFieldP2G_APIC builds rhs (ch10) and the
                                        invariant Jacobi diagonal (ch11) together
                                        -> loop <= cg_max_iterations: Ax_CG launches the fused
                                        applyPhaseFieldOperator
                                        + dot products/grid updates, relative tolerance
                                        ||r_k|| <= cg_tolerance * ||r_0||
                                        -> update_grid_phase (solution written to ch7 as dc)
7. resolveCollision()                   collideWithGround: sticky walls, velocity zeroed in a
                                        boundary_thickness(4)-cell layer
8. transferG2P(dt, ...)                 G2P_APIC writes inactive F/B/phase buffers, then
                                        swaps their pointers (no full-array D2D copies)
9. particles->reorder()                 rebuild next ordering; positions use pointer ping-pong
```

There is no per-step device-to-host rendering copy. Consumers explicitly choose one of:

- GUI: map CUDA-registered position/color VBOs, copy `d_pos/d_color` device-to-device,
  unmap, then draw through VAO + GLSL.
- Headless benchmark/diagnostics: copy positions to host once after all requested steps.

## Build-mode boundary

`GMPM_HEADLESS` is a CMake option and a target-wide 0/1 macro. In headless mode CMake
does not find graphics packages and excludes `render/` plus `third_party/lodepng/` from
both source and header lists. The G2P color argument/write and particle color allocation
are also preprocessed out. `app/Benchmark.cpp` is renderer-independent and shared by
both entry points.

Timing: persistent cudaEvents measure preprocess/simulation inside integrate; CFL timing is in
`Simulator::simulateStick`. Adaptive timestep: `MPMSimulator::computeDt` reduces the max
particle velocity every substep, `dt = min(dtDefault, cfl_coefficient*dx/maxVel)`.

## Kernel launch-configuration conventions

| Type | Configuration | Used by |
|---|---|---|
| particle-level | `<<<ceil(n/256), 256>>>` | constitutive, init, reduction first stages |
| physical-page | `<<<_numTotalPage, 64>>>` | grid update/collision/CG grid ops (64 = 4^3 cells/page) |
| virtual-page | `<<<_numVirtualPage, 256>>>` | P2G/G2P/phase-field transfers (one block per 256-particle virtual page; 6^3 shared-memory halo, writes back to 8 adjacent pages) |
| reduction | 128 threads + multi-level kernel loop | getNorm_b / getDotProduct / paired initial CG reduction / getMaxParticleVel_c |

Channel and buffer layouts: see data-layout.md. Build/run: see build-and-run.md.

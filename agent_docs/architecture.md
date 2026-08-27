# Architecture

## Directory layout

```
GPU_MPM/
├── core/         Simulation core data structures and orchestration
│   ├── Setting.h        All compile-time constants (precision, grid, scene/model
│   │                    selection, physics constants, channel semantics)
│   ├── Simulator.*      MPMSimulator: top-level orchestrator, owns shared device resources
│   ├── Models.h         Model = Particles + Material bundle
│   ├── Materials.*      ElasticMaterial: Lame-parameter container (no constitutive code)
│   └── Particles.*      Particles: particle SoA container (kernels in kernels/ParticleKernel.cu)
├── grid/         Sparse background grid
│   ├── SPGrid.*         Page-pool memory, 15 channel pointers, clear()
│   ├── SPGridMask.*     Morton bit-mask computation (hardcoded 4^3-cells/page convention)
│   └── Transformer.*    DomainTransformer: page topology / hash table / virtual-page mapping
│                        (kernels in kernels/TransformerKernel.cu)
├── kernels/      All CUDA kernels and the integration pipeline
│   ├── TimeIntegrator.cuh/.cu     MPMTimeIntegrator base class + grid-level kernels
│   │                              (updateGrid, collideWithGround, ...)
│   ├── ExplicitTimeIntegrator.cu  Explicit integrator: integrate() pipeline, constitutive
│   │                              kernels, phase-field CG solver
│   ├── P2GKernel.cu/.cuh          P2G_APIC, volP2G_APIC, preConditionP2G_APIC, AxP2G_APIC
│   ├── G2PKernel.cu/.cuh          G2P_APIC, AxG2P_APIC, matrixMatrixMultiplication
│   ├── ParticleKernel.cu          Particle sorting (hash/morton/counting sort), velocity
│   │                              reduction, color update
│   ├── TransformerKernel.cu       Page-boundary marking, hash-table build, adjacent-page
│   │                              supplement, virtual-page generation
│   ├── CudaKernelTools.cu/.cuh    Arbitrary-length int prefix sums (hand-written path
│   │                              used instead of thrust for small inputs)
│   └── cuda_tools.h               CUDA_SAFE_CALL etc.
├── math/         QRSVD.hpp / givens.hpp: 3x3 SVD via Givens rotations (namespace __GEIGEN__)
├── io/           LoadSample.*: OBJ vertex reader, SDF rejection sampling
├── render/       gl_main.cpp (GLUT main loop), glmainHead.h (render globals),
│                 gl_texture.h (PNG texture)
└── third_party/lodepng/    PNG decoder (third party, do not modify)
```

Note: several classes have member function *definitions* inside kernels/*.cu
(e.g. `Particles::sort_by_offsets` in ParticleKernel.cu, `DomainTransformer::establishHashmap`
in TransformerKernel.cu) because those members launch kernels. This host/device co-location
is an intentional project convention, not a mistake.

## Class map and ownership

```
gl_main.cpp (main, GLUT callbacks)
   └── global MPMSimulator simulatorMPM
        ├── owns shared device resources: d_keyTable/d_valTable (hash table),
        │   d_memTrunk (18n scratch), d_masks
        ├── Model
        │    ├── Particles        (particle data; holds non-owning pointers to Simulator resources)
        │    └── ElasticMaterial  (lambda/mu/kappa/density/volume/parabolic_M parameters)
        ├── SPGrid                (page pool d_grid + 15 channel pointers + CG dense vectors)
        ├── DomainTransformer     (page topology; d_offsets aliases Particles::cell_id)
        └── ExplicitTimeIntegrator (holds a non-owning pointer to d_memTrunk)
```

Initialization order (`MPMSimulator::build()`, **must not be reordered**, see conventions.md):
`SPGridMask::Cal_Masks` -> `MallocDeviceMEM` (hash table/scratch) -> `buildModel`
-> `buildGrid` -> `buildTransformer` -> `buildIntegrator`.

## Per-step pipeline (ExplicitTimeIntegrator::integrate, one or more substeps per frame)

```
1. trans->rebuild()                     particle sort by cell_id + page topology/hash rebuild
2. computeCellIndex()                   calcIndex: smallest node index per particle (int3)
3. computeForceCoefficient(model)       constitutive dispatch by Energy_Model:
                                        2 -> applyVonMises (SVD -> plastic return mapping
                                        -> phase-field degradation -> FP/stress contribution)
4. transferP2G(dt, ...)                 grid->clear() + P2G_APIC (scatter mass/momentum/
                                        internal force/phase field to channels)
5. updateGrid(dt, ...)                  updateGrid_kernel: momentum->velocity, +gravity_y*dt,
                                        add internal force, normalize ch7 (guarded)
6. if Energy_Model != 0: phase-field CG transferVolP2G (rhs -> ch10) -> Jacobi preconditioner (ch11)
                                        -> loop <= cg_max_iterations: Ax_CG (AxG2P_APIC+AxP2G_APIC)
                                        + dot products/grid updates, relative tolerance
                                        ||r_k|| <= cg_tolerance * ||r_0||
                                        -> update_grid_phase (solution written to ch7 as dc)
7. resolveCollision()                   collideWithGround: sticky walls, velocity zeroed in a
                                        boundary_thickness(4)-cell layer
8. transferG2P(dt, ...)                 G2P_APIC + 3 D2D memcpys (F, B, phase written back
                                        from d_memTrunk staging)
9. particles->reorder()                 gather particle attributes back to storage order
```

Timing: cudaEvents measure preprocess/simulation inside integrate; CFL timing is in
`Simulator::simulateStick`. Adaptive timestep: `MPMSimulator::computeDt` reduces the max
particle velocity every substep, `dt = min(dtDefault, cfl_coefficient*dx/maxVel)`.

## Kernel launch-configuration conventions

| Type | Configuration | Used by |
|---|---|---|
| particle-level | `<<<ceil(n/256), 256>>>` | constitutive, init, reduction first stages |
| physical-page | `<<<_numTotalPage, 64>>>` | grid update/collision/CG grid ops (64 = 4^3 cells/page) |
| virtual-page | `<<<_numVirtualPage, 256>>>` | P2G/G2P/phase-field transfers (one block per 256-particle virtual page; 6^3 shared-memory halo, writes back to 8 adjacent pages) |
| reduction | 128 threads + multi-level kernel loop | getNorm_b / getDotProduct / getMaxParticleVel_c |

Channel and buffer layouts: see data-layout.md. Build/run: see build-and-run.md.

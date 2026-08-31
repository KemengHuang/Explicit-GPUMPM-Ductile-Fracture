# Data Layout (the easiest place to break things)

## 1. Particle attributes (SoA, `Particles`, core/Particles.cuh)

All 9-component attributes are stored component-major: `arr[parid + component * numParticle]`.

| Member | Meaning | Components |
|---|---|---|
| `d_F` / `d_nextF` | active/inactive deformation-gradient buffers (pointer-swapped after G2P) | 9 |
| `d_B` / `d_nextB` | active/inactive APIC affine buffers (pointer-swapped after G2P) | 9 |
| `d_contribution` (held by the integrator; kernel parameter name `d_sigma`) | stress contribution P.F^T.V | 9 |
| `d_phase_C` / `d_phase_C_sort` | active/inactive phase buffers (pointer-swapped after G2P) | 1 |
| `d_maxPsi` | history maximum of tensile elastic energy (fracture driving force) | 1 |
| `d_g` / `d_alpha` | degradation function value / equivalent plastic strain | 1 |
| `d_vol` | current volume = vol0 . det(F) | 1 |
| `d_FP` | phase-field Poisson coefficient 4.L0.(1-theta).maxPsi/G_c + 1 | 1 |
| `d_pos` / `d_orderedVel` etc. | position/velocity/mass | 3/3/1 |
| `d_color` | packed RGBA, GUI builds only (`GMPM_HEADLESS=0`) | 1 |
| `cell_id` | 64-bit morton key (see section 3) | 1 |
| `d_indices` / `d_indexTrans` | sorted -> mass index / sorted -> storage index | 1 |
| `d_smallestNodeIndex` | smallest node of each particle's 3x3x3 neighborhood (int3) | — |

## 2. G2P double buffers and sorting scratch

`d_memTrunk` is allocated by `MPMSimulator` (`18 * numParticle` scalars) and is the
alternate backing store for F/B:

```
[0,     9n)  -> one F buffer
[9n,   18n)  -> one B buffer
```

The other F/B pair is owned by `Particles`. G2P always writes the inactive pair and
the host swaps `d_F/d_nextF` and `d_B/d_nextB`; no full-array write-back copy occurs.
Sorting never aliases these buffers. It owns `d_sortScratch`, sized for one 64-bit key
and one 32-bit index per particle, and also reuses that allocation for scalar-history
reordering. Positions similarly ping-pong between `d_pos` and `d_orderedPos`.

## 3. Morton key / hash table / page layout

- Page = 4^3 = 64 cells. `cell_id` (64-bit): low 12 bits = in-page cell offset
  (2 bits per axis, starting at bit 2), high 52 bits = page morton code.
- `h_masks[3]`/`d_masks`: bit-spread masks for the x/y/z components, computed by
  `SPGridMask::Cal_Masks()` — **4^3 cells/page and 2 bits per axis are hardcoded
  conventions** (`>>12`, `&0xfc>>2`, `0xfffff000`, ...). Changing the page size is a
  project-wide rewrite.
- Hash table `d_keyTable/d_valTable` (owned by MPMSimulator,
  `tableSize = 36000.rateSize^3.MEMORY_SCALE`): open addressing, probe from
  `key % tableSize` with collision stride **+127**, empty slot `0xffffffffffffffff`.
  - **Two writers**: `Particles::sort_by_offsets` (rebuilds it during particle sort)
    and `DomainTransformer::establishHashmap` (page topology) operate on the same
    table; the ordering constraint is guaranteed only by integrate()'s call order.
- Adjacency: `d_adjPage[7][page]` (8-neighborhood minus self, precomputed by the
  transformer); P2G/G2P write back via `block==0 ? own page : d_adjPage[block-1]`.

## 4. SPGrid channels (CH_STRUCT, 15 channels, page stride MEMOFFSET bytes)

`MEMOFFSET = 64 cells * 15 ch * sizeof(T)` (7680 for double, 3840 for float).
Memory is "SoA within a page, AoS across pages": channel `c`, page `p`, cell `i`
lives at `*(T*)((ull)d_channels[c] + p*MEMOFFSET + i*sizeof(T))` (the code uses the
equivalent cell-indexed form).

| Channel | Semantics | Written by | Read by |
|---|---|---|---|
| ch0 | cell mass | P2G_APIC | updateGrid |
| ch1-3 | momentum, velocity after updateGrid | P2G_APIC / updateGrid | updateGrid / G2P_APIC |
| ch4-6 | internal force -sigma.grad_w | P2G_APIC | updateGrid |
| ch7 | phase field, three states: sum(w.c) after P2G -> normalized c after updateGrid -> CG increment dc after update_grid_phase | P2G / updateGrid / CG | G2P_APIC |
| ch8 | sum of interpolation weights (normalization denominator) | P2G_APIC | updateGrid |
| ch9 | activity tag (+0.01 per contribution; >1e-6 = active) | P2G_APIC | updateGrid |
| ch10 | phase-field equation right-hand side | phaseFieldP2G_APIC | CG (copied to d_grid_r) |
| ch11 | CG Jacobi preconditioner diagonal | phaseFieldP2G_APIC (once per step) | precondition_subd |
| ch12-14 | **unused** (reserved) | — | — |

The CG dense vectors (`d_grid_r/mr/s/q/x/temp`, SPGrid members) are indexed
`page_idx*64 + cell`, which differs from the channel layout.
`applyPhaseFieldOperator` reads `grid_s`, computes the former G2P gradient in registers,
and writes `grid_q` with that dense index.

## 5. Prefix-sum buffers

`CudaKernelTools.cu` keeps a file-scope (anonymous namespace) `recursive_sum`
holding per-block sums for all recursion levels; allocate once with
`Allocate_Prefix_Sum_RecursiveMem_Int(upper_bound)`.
`Ex_Prefix_Sum_Int` writes `out[1..Number]`; **`out[0]` must be zeroed by the caller**
(see the memsets in ParticleKernel/Transformer).
`d_virtualPageOffset` is allocated with exactly zero slack
(`_numPage+1 <= _numParticle+1`) — be careful when changing how `_numPage` is computed.

## 6. Degenerate-cell guards (float robustness)

At far stencil corners a cell can have a nonzero activity tag but a (near-)zero
mass/weight. In float builds such values underflow to exactly 0 and division
produces inf/NaN (double stays representable). `updateGrid_kernel` therefore
zeroes velocity/phase on cells with `mass <= 1e-30` and skips the `C/W`
normalization when `W <= 1e-30`. See known-issues.md for the full diagnosis.

## 7. CUDA-OpenGL output boundary

GUI mode allocates OpenGL position/color VBOs once and registers them with CUDA using
`cudaGraphicsGLRegisterBuffer`. After a simulation step it maps both resources, copies
`Particles::d_pos` and `Particles::d_color` device-to-device, and unmaps before the GL
draw. The VAO consumes positions as three scalars (GL converts double attributes to the
shader's `vec3`) and colors as normalized four-byte RGBA. There is no persistent host
color array and no per-frame `glBufferData` upload.

Headless mode does not allocate or compile `d_color`; only an explicit final diagnostic
copy of positions reaches host memory.

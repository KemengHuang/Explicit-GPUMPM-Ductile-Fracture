# Data Layout (the easiest place to break things)

## 1. Particle attributes (SoA, `Particles`, core/Particles.cuh)

All 9-component attributes are stored component-major: `arr[parid + component * numParticle]`.

| Member | Meaning | Components |
|---|---|---|
| `d_F` | deformation gradient | 9 |
| `d_B` | APIC affine matrix | 9 |
| `d_contribution` (held by the integrator; kernel parameter name `d_sigma`) | stress contribution P.F^T.V | 9 |
| `d_phase_C` / `d_phase_C_sort` | phase field, storage order / sorted order | 1 |
| `d_maxPsi` | history maximum of tensile elastic energy (fracture driving force) | 1 |
| `d_g` / `d_alpha` | degradation function value / equivalent plastic strain | 1 |
| `d_vol` | current volume = vol0 . det(F) | 1 |
| `d_FP` | phase-field Poisson coefficient 4.L0.(1-theta).maxPsi/G_c + 1 | 1 |
| `d_pos` / `d_orderedVel` etc. | position/velocity/mass/color | 3/3/1/1 |
| `cell_id` | 64-bit morton key (see section 3) | 1 |
| `d_indices` / `d_indexTrans` | sorted -> mass index / sorted -> storage index | 1 |
| `d_smallestNodeIndex` | smallest node of each particle's 3x3x3 neighborhood (int3) | — |

## 2. d_memTrunk contract (allocated by MPMSimulator, `18 * numParticle` scalars)

The only layout in use (APIC), staging for G2P followed by D2D copies:

```
[0,     9n)  -> new F staging
[9n,   18n)  -> new B staging
```

The sorting pipeline (sort_by_offsets/reorder) also reuses it as scratch via
`unsigned long long*` / `int*` casts. **Before resizing it, check both the G2P
write-back and the sorting usage.**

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
| ch10 | phase-field equation right-hand side | volP2G_APIC | CG (copied to d_grid_r) |
| ch11 | CG Jacobi preconditioner diagonal | preConditionP2G_APIC | precondition_subd |
| ch12-14 | **unused** (reserved) | — | — |

The CG dense vectors (`d_grid_r/mr/s/q/x/temp`, SPGrid members) are indexed
`page_idx*64 + cell`, which differs from the channel layout — AxG2P_APIC /
AxP2G_APIC read/write `grid_s`/`grid_q` with that index directly.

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

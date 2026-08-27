# Known Issues and Technical Debt

## Suspected bugs (awaiting author confirmation — do NOT fix on your own)

1. **NeoHookean-path `Psi_vol` formula inconsistency**: `computeContributionNeoHookean`
   (Energy_Model==1) in `kernels/ExplicitTimeIntegrator.cu` uses `(J-1)/2`, while
   `applyVonMises` (Energy_Model==2) uses the standard `(J^2-1)/2`. The former is not
   stress-free at J=1 (d/dJ = 1/2 - 1/J = -1/2 there), so it is almost certainly a typo.
   Only affects the currently-uncompiled Energy_Model==1 path.
2. **`io/LoadSample.cpp` `minCorner[1]` overwrite**: `Initial_data` computes `minCorner`
   uniformly for all axes, then overwrites `minCorner[1]` with `center[1] + 0.25*res[1]`
   (a FIXME comment marks the spot). Scene hack or typo — for the dragon scene it raises
   the sampled object near the domain top; looks intentional but is undocumented.
3. **Divergent `__syncthreads()` in `G2P_APIC` / `AxG2P_APIC`**: located inside
   `if (relParid < ...)` branches — UB on pre-Volta architectures, and there are no
   shared-memory writes between the barriers, so they are likely leftovers. Works fine
   on current GPUs; left untouched.
4. `render/glmainHead.h`: `Vector4DF::operator+(float)`/`operator-(float)` look wrong
   on the `w` component (no callers; kept as-is).

## Fixed bugs

Refactor (2026-08):

- `SPGrid::~SPGrid` double-freed `d_grid`/`d_channels` (now calls `SPGrid_MEM_Free()` once).
- `CUDA_SAFE_CALL` exited with `exit(0)` on error (now `exit(1)`).
- `updateGrid_kernel` used the float intrinsic `__fdividef` on double data (now plain `/`).
- `CudaKernelTools` prefix sums read uninitialized shared memory in tail blocks and had
  a divergent barrier (rewritten with zero padding).
- `drawInfo` FPS divide-by-zero.
- `MPMSimulator` constructor assigned `_currentFrame` twice and never initialized `_currentTime`.

Explicit warp masks (2026-08): all `__activemask()` reductions replaced — P2G-family
kernels compute the participating-lane mask with `__ballot_sync(0xffffffff, hasParticle)`
before the branch; warp reductions (`calVelSqur`/`mymaxF`/`mysumFsquare`/`mysumFm`/`myDotSum`)
use full-warp `0xffffffff` with neutral elements for invalid lanes, eliminating reads of
exited lanes' register garbage and divergent `__syncthreads()`.

Dot-product/norm reductions MAX -> SUM (2026-08, author-confirmed): after `myDotSum`
computed correct per-block partial sums, the multi-level reduction reused `mysumFm`,
a **max** reduction, so `getDotProduct` returned the max block partial instead of the
global dot product whenever there was more than one block. `mysumFsquare`/`mysumFm` are
now SUM — `getDotProduct` is a true dot product and `getNorm_b` a true 2-norm (was
effectively an inf-norm). This changes the phase-field CG trajectory by design. The
CFL reductions (`calVelSqur`/`mymaxF`) remain genuine max reductions.

**float performance collapse — full diagnosis and fix** (2026-08): far-corner stencil
cells can hold a nonzero activity tag (+0.01 per contribution regardless of weight) while
their mass `sum(m.w)` is tiny. In float such masses underflow to exactly 0 (double keeps
~1e-46), so `1/mass` in `updateGrid_kernel` became inf and `momentum*inf` became NaN.
G2P wrote NaN into `d_F` (instrumentation confirmed `d_F` was the first buffer to go bad,
spreading 1->4->7 particles), then `vol`/`sigma`/rhs(ch10) went NaN, and the phase-field
CG burned all 100 iterations every step against an unreachable absolute tolerance. Fixes:
1. `updateGrid_kernel` zeroes velocity/phase on cells with `mass <= 1e-30` (revives the
   author's own commented-out mass guard; physically inert since such cells have ~0 G2P
   weight). In double, degenerate cells change from ~3 m/s junk velocity to 0.
2. `C/W` phase normalization guarded by `W > 1e-30`.
3. CG stopping criterion is now relative: `||r_k|| <= cg_tolerance * ||r_0||`.
4. CG breakdown guards: break on `s_dot_q <= 0` or NaN residual.
Verified: 500+ steps in float with zero NaN in all buffers and normal CG convergence.

## Removed features (recoverable from git history)

Deleted during the cleanup (broken or never finished); see `git log --follow` on the
pre-restructure files to recover:

- TRANSFER_SCHEME=0/2 (conflict-free APIC / MLS) kernels and dispatch: hardwired for
  512 threads, mismatched with the 256-thread launches, already unrunnable.
- FLIP: only ever existed as commented-out code.
- `P2G_APIC2` / `G2P_APIC2`: copy-paste duplicates of the main kernels, no callers.
- `PullGrid`: hardcoded two-sphere pulling scenario; its only call site was commented out.
- `MPM_SIM_TYPE` / implicit integrator: never implemented; the macro only picked a default dt.
- Dead reduction chains `getMaxParticleVel`/`_b`, `calcMaxVel`, `atomicMaxf` (wrong for
  double anyway), the dense-page-table variant `registerPage_km`/`findPage_km`,
  `gather3DShared`, `InnerProduct`, `calcMaxVel2`.
- Unused members: `d_pageId/d_page_offset`, `d_min/_min`, `_phaseC_trans`,
  `SPGrid::innerProductR/_maxVel`, `MPMSimulator::d_maxVelSquared`, macros
  `PARA_GAMA/PARA_P/GEOMETRY_TYPE`.
- Render-side dead code: unimplemented screenshot switch, `light[1]`, empty `init_ratio`, etc.

## Performance opportunities (deliberately not done, rough priority order)

1. **Three full-array D2D memcpys after G2P** (F, B, phase; 36n.sizeof(T) round trip per
   substep): G2P_APIC could write `d_F/d_B/d_phase_C` directly via `d_indexTrans`.
   Safest first optimization.
2. **CG inner loop launches a chain of small kernels per iteration**, and
   `getNorm_b`/`getDotProduct` contain D2H syncs: consider kernel fusion and double
   buffering to remove host round trips.
3. `volP2G_APIC` and `preConditionP2G_APIC` recompute the same B-spline weights and could
   merge; `AxG2P_APIC`+`AxP2G_APIC` launch as a pair every iteration and could fuse.
4. All kernel parameters lack `__restrict__`; channel pointers go through a `T**`
   double indirection — consider base+offset addressing or `__ldg`.
5. 9-component particle attributes are read with stride `parid + i*numParticle`
   (one transaction per component); AoS or padded layouts could improve bandwidth.
6. Small page-level kernels (updateGrid/collide/update_grid_phase) could fuse to cut
   launch overhead.

## Rendering tech debt

Fixed-pipeline OpenGL + `GL_POINT_SPRITE_ARB`/`GL_VERTEX_PROGRAM_POINT_SIZE_NV`
extensions + `GL_LUMINANCE` (deprecated). Works, but it is legacy; a modern pipeline
rewrite is out of scope.

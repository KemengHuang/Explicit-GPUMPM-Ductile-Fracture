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
CG burned through the full configured iteration cap against an unreachable absolute tolerance. Fixes:
1. `updateGrid_kernel` zeroes velocity/phase on cells with `mass <= 1e-30` (revives the
   author's own commented-out mass guard; physically inert since such cells have ~0 G2P
   weight). In double, degenerate cells change from ~3 m/s junk velocity to 0.
2. `C/W` phase normalization guarded by `W > 1e-30`.
3. CG stopping criterion is now relative: `||r_k|| <= cg_tolerance * ||r_0||`.
4. CG breakdown guards: break on `s_dot_q <= 0` or NaN residual.
Verified: 500+ steps in float with zero NaN in all buffers and normal CG convergence.

Performance/correctness refactor (2026-09):

- Removed two divergent, redundant barriers from `G2P_APIC`; the shared halo is
  read-only after the single unconditional load barrier. The obsolete `AxG2P_APIC`
  kernel was folded into `applyPhaseFieldOperator` and removed.
- G2P now uses pointer-swapped F/B/phase buffers instead of three full-array D2D copies;
  particle sorting has a separate scratch allocation, so it cannot alias live fields.
- `phaseFieldP2G_APIC` assembles the RHS and invariant Jacobi diagonal in one stencil
  pass. The diagonal is retained and applied in each CG iteration instead of rebuilt.
- The initial CG norm and dot product share one paired reduction and one D2H transfer.
- Sparse-grid clearing is limited to compact active pages. Fully overwritten transformer
  arrays are no longer cleared, and a duplicate page-count D2H transfer was removed.
- P2G/G2P/von-Mises launch bounds were profiled on an RTX 5090 (SM120) and set to improve
  occupancy without changing the 256-thread launch convention.
- Persistent timing events replace per-step event creation/destruction; redundant full
  device synchronizations were removed while preserving default-stream ordering.
- Removed the per-frame position/color D2H copies and CPU `glBufferData` uploads.
  GUI mode now maps CUDA-registered OpenGL VBOs, updates them device-to-device, and draws
  particles through a VAO/GLSL shader. A CMake headless mode excludes all render,
  lodepng, graphics dependencies, and particle color code from compilation.
- Headless 3x500-step A/B runs (discarding the first 20 steps of each run) reduced median
  wall time from 2.503 ms to 2.138 ms (14.6%) in the then-tested N=128, double, two-dragon
  configuration. Compute Sanitizer memcheck reports zero errors and zero leaks.
- Precision-switch rebuild bug: on Ninja/MSVC installations with localized
  `/showIncludes` output, editing `DOUBLE_PRECISION` rebuilt CUDA objects but could leave
  C++ objects at the previous ABI. CMake now explicitly depends every source on
  `Setting.h`, reconfigures when it changes, and varies a compile definition with the
  selected precision so every translation unit is rebuilt. The executable also prints
  its compiled precision at startup.

### Float collision/compiler portability fix (2026-09)

**Confirmed root cause:** `math/QRSVD.hpp::wilkinson_shift<T>` called
`std::copysign` inside a `__host__ __device__` function. The overload selected by MSVC
depends on `T`:

- For `T=float`, MSVC 19.51's `<cmath>` inline overload calls the host intrinsic
  `__copysignf`. NVCC emitted warning #20011 (host function called from host/device
  code), and the device Wilkinson shift/SVD became invalid during collision.
- For `T=double`, `<cmath>` imports the C `copysign(double,double)` overload, which CUDA
  declares as a recognized `__device_builtin__`; that path did not make the forbidden
  host call. Double therefore appeared healthy for a toolchain-dispatch reason, not
  merely because it has more mantissa bits.

The implementation now computes the magnitude once and applies the sign with
`d >= 0 ? magnitude : -magnitude`. This is numerically equivalent for the finite values
used by the Wilkinson shift and is valid in both host and device compilation.

**Separate latent UB (not the primary cause of this incident):** P2G's segmented
reduction evaluated `uint32_mark << (laneid + 1)`, which shifts by 32 at lane 31.
Fixing this alone did **not** repair the sticky float collision; fixing `copysign` did.
The shift is nevertheless now guarded because C++ leaves it undefined and future
compilers need not preserve the currently benign result. Global `--use_fast_math` was
also removed from the accuracy-sensitive float constitutive path as a conservative
correctness measure, but it was not the confirmed cause.

Regression evidence (two-dragon scene, step 3000): before the `copysign` fix the
VS2026 float build had separation `-0.07276` and relative Z velocity `-0.58886`
(continued interpenetration/sticking). After the fix, MSVC 19.44/19.51 and SM86/SM120
all report separation about `+0.31564` and relative Z velocity about `+1.76077`
(rebound). Double reports about `+1.76053`. All tracked arrays are finite, render color
coupling has zero mismatches, and Compute Sanitizer reports zero errors/leaks.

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
- Legacy `glmainHead.h`, fixed-function matrix/light state, immediate-mode box drawing,
  client arrays, and GLUT bitmap overlay; superseded by explicit MVP + VAO/GLSL rendering.

## Remaining performance opportunities (rough priority order)

1. **P2G remains the dominant kernel** (about 41% of profiled kernel time). Further gains
   likely require changing the segmented reduction/data layout rather than launch tuning.
2. Multi-iteration CG still performs host round trips for recurrence scalars and the
   stopping test. A device-driven/cooperative solver or CUDA conditional graph could
   remove them, but requires a larger synchronization redesign.
3. Nine-component particle attributes are read component-major
   (`parid + i*numParticle`); a measured AoSoA layout may improve locality at the cost of
   a project-wide data-layout migration.
4. Small page-level kernels (updateGrid/collide/update_grid_phase) could fuse, although
   current profiles show they are individually below 0.3%.

`__restrict__`, direct grid-base addressing, 4-block P2G launch bounds, and padded shared
halos were benchmarked on SM120 and not retained because they did not improve median time.

## Remaining rendering tech debt

Particle rendering and data transport use CUDA-registered VBOs, a VAO, GLSL 3.30, and an
explicit CPU-computed MVP; the fixed-function matrix/light/client-state paths were
removed. FreeGLUT is still used for window creation/input and lodepng for the GUI sprite
texture. Both are completely absent from `GMPM_HEADLESS=ON` builds.

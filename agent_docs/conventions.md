# Conventions

## Encoding and text

- **All source files must be UTF-8 (no BOM).** Three files were historically GBK
  (converted); Chinese comments are fine, but the file must be UTF-8.
- Keep each file's existing line endings; never reformat whole files.

## Naming

- File names: kernel-related files use PascalCase (`P2GKernel.cu`); the render code
  keeps its legacy lowercase names (`gl_main.cpp`). **`kernal` is a purged historical
  misspelling — always write `kernel`.**
- Members: `_leadingUnderscore` (e.g. `_numParticle`); device pointers prefixed `d_`,
  host data `h_`, host mirrors of device pointers `hd_`.
- Compile-time switches/global constants: centralized in `Setting.h` (macros or
  `constexpr`). Do not introduce new magic numbers in .cu files.

## Kernel organization

- A class's kernels and their host wrapper functions live in the matching .cu under
  kernels/ (host member definitions in .cu files are an intentional convention;
  see architecture.md).
- Follow the launch-configuration table in architecture.md: particle-level 256
  threads, page-level 64 threads.
- Non-template declarations of `__global__` kernels go in the matching .cuh.
- Wrap every CUDA API call in `CUDA_SAFE_CALL` (kernels/cuda_tools.h).

## Hard constraints (violating these fails silently)

1. **Initialization order** (MPMSimulator::build): masks -> MallocDeviceMEM ->
   buildModel -> buildGrid -> buildTransformer -> buildIntegrator. buildTransformer
   needs `Particles::cell_id`; buildIntegrator needs `Particles::d_F`.
2. **Per-step order**: `trans->rebuild()` must precede P2G; `particles->reorder()`
   follows G2P. The hash table has two writers — see data-layout.md section 3.
3. **Page/morton hardcoded conventions**: 4^3 cells/page, 2 bits per in-page axis,
   MEMOFFSET = 64.15.sizeof(T). Anything beyond flipping the precision of `T` is a
   project-wide rewrite.
4. **Channel semantics**: the authoritative description is the CH_STRUCT comment in
   Setting.h; ch7/ch9 are polymorphic (meaning changes between pipeline stages) —
   check data-layout.md section 4 before reading/writing them.
5. **d_memTrunk / double-buffer / d_sortScratch** layout contract: data-layout.md section 2.
6. Physics formulas and constitutive parameters belong to the paper: **change
   structure, never numbers.** Suspected formula errors go to known-issues.md and
   get confirmed with the author.
7. Float robustness: keep the degenerate-cell guards in `updateGrid_kernel`
   (mass/weight thresholds) and the CG breakdown guards (data-layout.md section 6)
   intact — they are what makes float builds usable.
8. Device math/bit operations: in `__host__ __device__` templates, do not assume that
   an MSVC `std::<math>` float overload is device-callable; inspect NVCC warnings and
   prefer an explicitly device-safe equivalent. Never shift an integer by its bit width
   (the P2G lane-31 `uint32 << 32` bug is the reference failure).
9. Headless isolation: when `GMPM_HEADLESS=1`, no file under `render/` or
   `third_party/lodepng/`, no graphics package, and no particle color storage/kernel code
   may participate in the target. Keep shared CLI functionality under `app/`.

## Git

- The directory restructure was done with `git mv` (history preserved); removed
  features can be recovered from git history (see known-issues.md).
- Do not commit `build/`, `winbuild/`, `Output/` (covered by .gitignore).

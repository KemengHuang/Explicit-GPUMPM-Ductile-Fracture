#pragma once

#ifndef GMPM_HEADLESS
#define GMPM_HEADLESS 0
#endif

// =============================================================================
// Global compile-time configuration for the explicit GPU MPM simulator.
// All simulation-wide constants live here; kernels read them via this header.
// =============================================================================

// Floating-point precision. Undefine DOUBLE_PRECISION to build with float.
// MEMOFFSET is the byte stride of one grid page inside a channel:
// 64 cells per page (4^3) * 15 channels (CH_STRUCT) * sizeof(T).
#define DOUBLE_PRECISION
#ifdef DOUBLE_PRECISION
using T = double;
#define MEMOFFSET 7680
#else
using T = float;
#define MEMOFFSET 3840
#endif

// Grid configuration: N^3 background grid of cell size dx = 1/N.
constexpr const T rateSize = 1;
constexpr const unsigned int N = 128 * rateSize;
constexpr const T dx = 1.0 / N;
constexpr const T DX = dx;
constexpr const T one_over_dx = N;
constexpr const T D_inverse = 4.f * one_over_dx * one_over_dx;
// Number of 4^3-cell pages covering the dense grid (plus a 1-page halo ring).
constexpr const unsigned int space_page_num = (N / 4 + 2) * (N / 4 + 2) * (N / 4 + 2);
constexpr int Dim = 3;

// Sparse grid page pool is allocated as MEMORY_SCALE * dense grid size.
constexpr const T MEMORY_SCALE = 0.3f;
// Particle-count threshold above which thrust is used instead of the custom scan.
constexpr int pretype_threshold = 2500000;

// Scene selector (passed to MPMSimulator::build):
// 0: tube dropped onto the ground (Assets/sample/tube_100.obj)
// 1: two dragons colliding     (Assets/sample/two_dragons.sdf)
constexpr const int typem = 1;

// Material/fracture model selector:
// 0: fixed corotated, no fracture
// 1: neohookean, StK fracture
// 2: fixed corotated + von Mises plasticity + phase-field fracture (paper model)
#define Energy_Model 2

// Physical/numerical constants used by the kernels.
constexpr const T gravity_y = -10;              // gravitational acceleration along y
constexpr int boundary_thickness = 4;           // sticky boundary layer thickness in cells
constexpr int cg_max_iterations = 10000;          // phase-field CG solver iteration cap
constexpr const T cg_tolerance = 1e-3;          // relative to the initial residual norm
constexpr const T cfl_coefficient = 0.3f;       // dt <= cfl_coefficient * dx / max_vel

struct vector3T {
    T x;
    T y;
    T z;
};

// One grid page stores 64 cells; each cell owns one CH_STRUCT slot per channel.
// Channel semantics (see agent_docs/data-layout.md for details):
//   ch0     cell mass
//   ch1-3   momentum, then velocity after updateGrid
//   ch4-6   internal force (-sigma * grad_w contribution)
//   ch7     phase field: accumulated w*c -> normalized c -> CG increment dc
//   ch8     accumulated interpolation weight (normalization denominator)
//   ch9     activity tag (>1e-6 marks the cell as active)
//   ch10    right-hand side of the phase-field Poisson equation
//   ch11    Jacobi preconditioner diagonal for the CG solver
//   ch12-14 unused (reserved)
struct CH_STRUCT {
    T ch0;
    T ch1;
    T ch2;
    T ch3;
    T ch4;
    T ch5;
    T ch6;
    T ch7;
    T ch8;
    T ch9;
    T ch10;
    T ch11;
    T ch12;
    T ch13;
    T ch14;
};

static_assert(sizeof(CH_STRUCT) * 64 == MEMOFFSET,
    "MEMOFFSET must match 64 cells * 15 channels * sizeof(T)");

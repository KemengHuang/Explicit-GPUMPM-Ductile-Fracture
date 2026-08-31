#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "core/Setting.h"



    __global__ void G2P_APIC(
        const int numParticle, const int* d_targetPages, const int* d_virtualPageOffsets, const int3* smallest_nodes,
        int* d_block_offsets, int* d_cellids, int* d_indices, int* d_indexTrans, vector3T* d_sorted_positions, T* d_sorted_C, T* d_sorted_C_sort,
#if !GMPM_HEADLESS
        unsigned int* d_color,
#endif
        vector3T* d_sorted_velocities,
        T** d_channels, const T* d_sorted_F, T* d_next_F, T* d_next_B, T dt, int** d_adjPage);


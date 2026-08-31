#include "core/Particles.cuh"
#include "kernels/cuda_tools.h"

Particles::Particles() {}

void Particles::initialize(unsigned int numParticle, int tableSize, const T* h_mass, const vector3T* h_pos, vector3T* h_vel, unsigned long long* dp_dmasks, unsigned long long* keyTable, int* valTable, T* _memTrunk) {
    _numParticle = numParticle;
    _tableSize = tableSize;
    Particles_Malloc_MEM();

    d_memTrunk = _memTrunk;
    d_nextF = d_memTrunk;
    d_nextB = d_memTrunk + 9 * _numParticle;
    d_keyTable = keyTable;  ///< offset (morton code)
    d_valTable = valTable;  ///< sparse page id
    _dmasks = dp_dmasks;

#if !GMPM_HEADLESS
    std::vector<unsigned int> initialColor(numParticle);
    for (unsigned int i = 0; i < numParticle; i++) {
        initialColor[i] = (static_cast<unsigned int>((1) * 255) << 24) |
            (static_cast<unsigned int>((0.5) * 255.0f) << 16) |
            (static_cast<unsigned int>((0.5) * 255.0f) << 8) |
            static_cast<unsigned int>((0.0) * 255.0f);
    }
    CUDA_SAFE_CALL(cudaMemcpy(d_color, initialColor.data(),
        sizeof(unsigned int) * _numParticle, cudaMemcpyHostToDevice));
#endif

    initialize_kernel(h_mass, h_pos, h_vel);
}

void Particles::Positions_Back_Host(std::vector<vector3T>& h_pos) {
    CUDA_SAFE_CALL(cudaMemcpy(&h_pos[0], d_pos, sizeof(vector3T) * _numParticle, cudaMemcpyDeviceToHost));
}

void Particles::Particles_Malloc_MEM() {
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_indices, sizeof(int) * _numParticle));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_indexTrans, sizeof(int) * _numParticle));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_numBucket, sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_particle2bucket, sizeof(int) * _numParticle));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_bucketSizes, sizeof(int) * (_tableSize<<6)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_bucketOffsets, sizeof(int) * (_tableSize<<6)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_sortScratch,
        (sizeof(unsigned long long) + sizeof(int)) * _numParticle));

    // The exclusive scan writes bucketOffsets[i+1]; slot 0 must start at zero.
    CUDA_SAFE_CALL(cudaMemset(d_bucketOffsets, 0, sizeof(int)));

    /// alias
    const unsigned int particle_array_size = _numParticle + 2;

    CUDA_SAFE_CALL(cudaMalloc((void**)&cell_id, sizeof(unsigned long long) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_mass, sizeof(T) * particle_array_size));

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_orderedMass, sizeof(T) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_pos, sizeof(vector3T) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_orderedVel, sizeof(vector3T) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_orderedPos, sizeof(vector3T) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_smallestNodeIndex, sizeof(int3) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&velSqu, sizeof(T) * particle_array_size));

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phase_C, sizeof(T) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phase_C_sort, sizeof(T) * particle_array_size));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_maxPsi, sizeof(T) * particle_array_size));
#if !GMPM_HEADLESS
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_color, sizeof(unsigned int) * particle_array_size));
#endif

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_vol, sizeof(T) * _numParticle));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_FP, sizeof(T) * _numParticle));

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_g, sizeof(T) * _numParticle));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_alpha, sizeof(T) * _numParticle));

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_FAllocation, sizeof(T) * 9 * _numParticle));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_BAllocation, sizeof(T) * 9 * _numParticle));
    d_F = d_FAllocation;
    d_B = d_BAllocation;
}

Particles::~Particles() {
    CUDA_SAFE_CALL(cudaFree(d_smallestNodeIndex));
    CUDA_SAFE_CALL(cudaFree(d_orderedVel));
    CUDA_SAFE_CALL(cudaFree(d_orderedPos));
    CUDA_SAFE_CALL(cudaFree(d_pos));
    CUDA_SAFE_CALL(cudaFree(d_indices));
    CUDA_SAFE_CALL(cudaFree(d_indexTrans));
    CUDA_SAFE_CALL(cudaFree(d_FAllocation));
    CUDA_SAFE_CALL(cudaFree(d_BAllocation));
    CUDA_SAFE_CALL(cudaFree(d_mass));
    CUDA_SAFE_CALL(cudaFree(d_orderedMass));
    CUDA_SAFE_CALL(cudaFree(d_numBucket));
    CUDA_SAFE_CALL(cudaFree(d_particle2bucket));
    CUDA_SAFE_CALL(cudaFree(d_bucketSizes));
    CUDA_SAFE_CALL(cudaFree(d_bucketOffsets));
    CUDA_SAFE_CALL(cudaFree(d_sortScratch));
    CUDA_SAFE_CALL(cudaFree(cell_id));
    CUDA_SAFE_CALL(cudaFree(velSqu));
    CUDA_SAFE_CALL(cudaFree(d_phase_C));
    CUDA_SAFE_CALL(cudaFree(d_phase_C_sort));
    CUDA_SAFE_CALL(cudaFree(d_maxPsi));
#if !GMPM_HEADLESS
    CUDA_SAFE_CALL(cudaFree(d_color));
#endif
    CUDA_SAFE_CALL(cudaFree(d_vol));
    CUDA_SAFE_CALL(cudaFree(d_FP));
    CUDA_SAFE_CALL(cudaFree(d_alpha));
    CUDA_SAFE_CALL(cudaFree(d_g));
}

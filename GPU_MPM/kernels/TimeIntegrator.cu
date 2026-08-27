#include"kernels/TimeIntegrator.cuh"
#include"kernels/cuda_tools.h"
#include"kernels/P2GKernel.cuh"
#include"kernels/G2PKernel.cuh"

__device__ int Bit_Pack_Mine(const unsigned long long& mask, const unsigned long long& data) {
    unsigned long long uldata = data; int count = 0; unsigned long long ulresult = 0;
    unsigned long long rmask = __brevll(mask);
    unsigned char lz;

    while (rmask && uldata) {
        lz = __clzll(rmask);
        uldata >>= lz;
        ulresult <<= 1;

        ulresult |= (uldata & 1);
        count++;
        uldata >>= 1;
        rmask <<= lz + 1;
        //count += (lz + 1);
    }
    //ulresult <<= 64 - count; // 64 means 64 bits ... maybe not use a constant 64 ...
    ulresult = __brevll(ulresult) >> (64 - count);
    return (int)ulresult;
}
__global__ void initMatrix_kernel(const int numParticle, T* d_matrix) {
    int parid = blockDim.x * blockIdx.x + threadIdx.x;
    if (parid >= numParticle) return;
    for (int i = 0; i < 9; i++)
        d_matrix[parid + i * numParticle] = ((i % 3) == (i / 3));
}

__global__ void calcIndex(
    const int numCell, const T one_over_dx, const int* d_cell_first_particles_indices,
    const vector3T* d_sorted_positions, int3* smallest_nodes) {
    int cellid = blockDim.x * blockIdx.x + threadIdx.x;
    if (cellid >= numCell) return;
    smallest_nodes[cellid].x = (int)((d_sorted_positions[d_cell_first_particles_indices[cellid]].x) * one_over_dx + 0.5f) - 1;
    smallest_nodes[cellid].y = (int)((d_sorted_positions[d_cell_first_particles_indices[cellid]].y) * one_over_dx + 0.5f) - 1;
    smallest_nodes[cellid].z = (int)((d_sorted_positions[d_cell_first_particles_indices[cellid]].z) * one_over_dx + 0.5f) - 1;
}

__global__ void updateGrid_kernel(const T dt, T** d_channels) {
    int idx = blockIdx.x;
    
    int cellid = (threadIdx.x);
    T tag = *((T*)((unsigned long long)d_channels[9] + idx * MEMOFFSET) + cellid);
    //printf("tag: %f\n", tag);
    if (tag > 0.000001f)
    {
		T mass = *((T*)((unsigned long long)d_channels[0] + idx * MEMOFFSET) + cellid);
        T C = *((T*)((unsigned long long)d_channels[7] + idx * MEMOFFSET) + cellid);
        //printf("C:  %f\n", C);
        T W = *((T*)((unsigned long long)d_channels[8] + idx * MEMOFFSET) + cellid);
        // Active tag with (near-)zero mass happens at far stencil corners where
        // the weight is tiny; in float builds the mass underflows to exactly 0
        // and 1/mass becomes inf, poisoning F through G2P. Give such cells zero
        // velocity instead (see agent_docs/known-issues.md).
        if (mass > (T)1e-30) {
			mass = 1.f / mass;
            // Guard against division by a (near-)zero weight sum: in float
            // builds FTZ flushes tiny W to 0 and C/W becomes inf, which then
            // poisons the phase-field CG (see agent_docs/known-issues.md).
            *((T*)((unsigned long long)d_channels[7] + idx * MEMOFFSET) + cellid) = (W > (T)1e-30) ? C / W : (T)0;
            *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cellid) *= mass;
            *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cellid) *= mass;
            *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cellid) *= mass;
            *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cellid) += gravity_y * dt;
            mass = dt * mass;
            for (int i = 0; i < Dim; i++) {
                T test = *((T*)((unsigned long long)d_channels[i + 4] + idx * MEMOFFSET) + cellid) * mass;

                if (!isnan(test) && !isinf(test)) {
                    *((T*)((unsigned long long)d_channels[i + 1] + idx * MEMOFFSET) + cellid) += test;
                }
            }
        }
        else {
            *((T*)((unsigned long long)d_channels[7] + idx * MEMOFFSET) + cellid) = 0;
            *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cellid) = 0;
            *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cellid) = 0;
            *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cellid) = 0;
        }

    }
}





__global__
void collideWithGround(unsigned long long* masks,
    unsigned long long* pageOffsets,
    T** d_channels)
{
	int idx = blockIdx.x;
	int cell = (threadIdx.x);

    int ci = cell / 16;
    int ck = cell - ci * 16;
    int cj = ck / 4;
    ck = ck % 4;

    int i = Bit_Pack_Mine(masks[0], pageOffsets[idx]) + ci;
    int j = Bit_Pack_Mine(masks[1], pageOffsets[idx]) + cj;
    int k = Bit_Pack_Mine(masks[2], pageOffsets[idx]) + ck;

    // sticky
    if (i <= boundary_thickness) if (*((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) < 0.f) {
        *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) = 0.f;
    }
    if (i > N - boundary_thickness) if (*((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) > 0.f) {
        *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) = 0.f;
    }
    if (j <= boundary_thickness) if (*((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) < 0.f) {
        *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) = 0.f;
    }
    if (j > N - boundary_thickness) if (*((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) > 0.f) {
        *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) = 0.f;
    }
    if (k <= boundary_thickness) if (*((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) < 0.f) {
        *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) = 0.f;
    }
    if (k > N - boundary_thickness) if (*((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) > 0.f) {
        *((T*)((unsigned long long)d_channels[3] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[1] + idx * MEMOFFSET) + cell) = 0.f;
        *((T*)((unsigned long long)d_channels[2] + idx * MEMOFFSET) + cell) = 0.f;
    }
}




MPMTimeIntegrator::MPMTimeIntegrator(int numParticle, T* dMemTrunk) :
    _numParticle(numParticle), d_memTrunk(dMemTrunk)
{
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_contribution, sizeof(T) * numParticle * 9));
}

MPMTimeIntegrator::~MPMTimeIntegrator() {
    CUDA_SAFE_CALL(cudaFree(d_contribution));
}

void MPMTimeIntegrator::initMatrix(unsigned int num_particle, T* matrix) {
    const unsigned int numthread = 256;
    const unsigned int numblock = (num_particle + numthread - 1) / numthread;
    initMatrix_kernel << <numblock, numthread >> > (num_particle, matrix);
}

void MPMTimeIntegrator::computeCellIndex(std::unique_ptr<DomainTransformer>& trans, std::unique_ptr<Particles>& particle) {
    const unsigned int numthread = 256;
    const unsigned int numblock = (trans->_numCell + numthread - 1) / numthread;
    calcIndex << <numblock, numthread >> > (trans->_numCell, one_over_dx, (trans->d_cell2particle),
        particle->d_orderedPos, particle->d_smallestNodeIndex);
}

void MPMTimeIntegrator::transferP2G(
    const T dt,
    std::unique_ptr<Particles>& geometry,
    std::unique_ptr<SPGrid>& grid,
    std::unique_ptr<DomainTransformer>& trans)
{
    grid->clear();
    const unsigned int blockNum = (unsigned int)trans->_numVirtualPage;
    const unsigned int threadNum = 256;


    P2G_APIC << <blockNum, threadNum >> > (geometry->_numParticle, 
        (const int*)trans->d_targetPage, 
        (const int*)trans->d_virtualPageOffset,
        geometry->d_smallestNodeIndex, 
        (const T*)d_contribution,
        trans->d_page2particle, 
        trans->d_particle2cell, 
        geometry->d_indices, 
        geometry->d_indexTrans, 
        geometry->d_orderedPos, 
        geometry->d_phase_C, 
        geometry->d_orderedMass,
        geometry->d_orderedVel, 
        geometry->d_B, 
        grid->d_channels, 
        trans->d_adjPage);

}





void MPMTimeIntegrator::updateGrid(const T dt, std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans)
{
    updateGrid_kernel << < trans->_numTotalPage, 64 >> > (dt, grid->d_channels);
}

void MPMTimeIntegrator::resolveCollision(std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans)
{
	
    collideWithGround << <trans->_numTotalPage, 64 >> > (grid->d_masks, trans->d_pageOffset, grid->d_channels);
}

void MPMTimeIntegrator::transferG2P(const T dt, std::unique_ptr<Particles>& geometry, std::unique_ptr<SPGrid>& grid,
    std::unique_ptr<DomainTransformer>& trans)
{
    const unsigned int blockNum = (unsigned int)trans->_numVirtualPage;
    const unsigned int threadNum = 256;

    G2P_APIC << <blockNum, threadNum >> > (geometry->_numParticle, 
        (const int*)trans->d_targetPage, 
        (const int*)trans->d_virtualPageOffset,
        geometry->d_smallestNodeIndex,
        trans->d_page2particle, 
        trans->d_particle2cell, 
        geometry->d_indices,
        geometry->d_indexTrans, 
        geometry->d_orderedPos, 
        geometry->d_phase_C, 
        geometry->d_phase_C_sort, 
        geometry->d_orderedVel, 
        grid->d_channels, 
        geometry->d_F, 
        geometry->d_B,
        d_memTrunk, dt, 
        trans->d_adjPage);
    CUDA_SAFE_CALL(cudaMemcpy(geometry->d_phase_C, geometry->d_phase_C_sort, sizeof(T) * geometry->_numParticle, cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(geometry->d_F, d_memTrunk, sizeof(T) * geometry->_numParticle * 9, cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(geometry->d_B, d_memTrunk + geometry->_numParticle * 9, sizeof(T) * geometry->_numParticle * 9, cudaMemcpyDeviceToDevice));
}
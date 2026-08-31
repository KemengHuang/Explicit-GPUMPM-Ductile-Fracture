#pragma once
#include <cuda_runtime.h>
#include "core/Setting.h"
#include <vector>

// Particle data container (structure-of-arrays on the device) plus the
// particle sorting / velocity-reduction kernels (kernels/ParticleKernel.cu).
//
// This class does not own the hash table (d_keyTable/d_valTable) nor the
// alternate F/B store d_memTrunk; both are allocated by MPMSimulator and shared
// with SPGrid / DomainTransformer / the time integrator. Ownership rules and
// buffer layouts are documented in agent_docs/data-layout.md.
class Particles {
public:
    Particles();
    void Particles_Malloc_MEM();
    ~Particles();
    void	initialize(unsigned int numParticle, int tableSize, const T* h_mass, const vector3T* h_pos, vector3T* h_vel, unsigned long long* _dmasks, unsigned long long* keyTable, int* valTable, T* _memTrunk);
    void    initialize_kernel(const T* h_mass, const vector3T* h_pos, vector3T* h_vel);
    void    sort_by_offsets(const unsigned int& blockNum, const unsigned int threadNum);
    void	reorder();
	void    getMaxParticleVel_c(T* maxVelSqared);
    void Positions_Back_Host(std::vector<vector3T>& h_pos);
public:
    /// input
    unsigned int     _numParticle;

    /// attribs
    unsigned long long* cell_id;        ///< 64-bit morton key per particle (see data-layout.md)
    T* d_mass;
    T* d_orderedMass;

    vector3T* d_pos;
    vector3T* d_orderedPos;
    vector3T* d_orderedVel;
    int3* d_smallestNodeIndex;

    T* velSqu;                          ///< per-block scratch of the max-velocity reduction

    /// auxiliary (sorting)
    int* d_indices;                     ///< sorted -> original particle index
    int* d_indexTrans;                  ///< sorted -> storage index, composed over reorder passes

    int _numBucket;
    int* d_numBucket;
    int* d_particle2bucket;
    int* d_bucketSizes;
    int* d_bucketOffsets;

    int   _tableSize;
    T* d_F;                             ///< deformation gradient, 9 scalars per particle
    T* d_B;                             ///< APIC affine matrix, 9 scalars per particle
    T* d_nextF;                         ///< inactive deformation-gradient buffer
    T* d_nextB;                         ///< inactive APIC-affine buffer
    T* d_vol;                           ///< current volume (vol0 * det F)
    T* d_FP;                            ///< phase-field coefficient of the Poisson equation

    T* d_memTrunk;                      ///< alternate F/B backing store, owned by MPMSimulator
    unsigned char* d_sortScratch;       ///< private key/index/reorder scratch
    unsigned long long* d_keyTable;     ///< hash keys (page morton codes), owned by MPMSimulator
    int* d_valTable;                    ///< hash values (sparse page ids), owned by MPMSimulator
    unsigned long long* _dmasks;

    T* d_phase_C;                       ///< phase field, storage order
    T* d_phase_C_sort;                  ///< phase field, sorted order
    T* d_maxPsi;                        ///< history maximum of the tensile elastic energy

    T* d_g;                             ///< phase-field degradation function value
    T* d_alpha;                         ///< equivalent plastic strain (hardening variable)

#if !GMPM_HEADLESS
    unsigned int* d_color;
#endif

private:
    T* d_FAllocation;                   ///< owning pointer; d_F/d_nextF are swapped aliases
    T* d_BAllocation;                   ///< owning pointer; d_B/d_nextB are swapped aliases
};

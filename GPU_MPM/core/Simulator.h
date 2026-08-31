#pragma once
#include "core/Setting.h"
#include "grid/SPGrid.h"
#include "core/Models.h"
#include "grid/Transformer.cuh"
#include "kernels/TimeIntegrator.cuh"
#include <memory>
#include <vector>
#include <string>

// Top-level orchestrator: owns the sparse grid, the domain transformer, the
// time integrator and all models, and drives one substep per simulateStick().
//
// Initialization order is fixed (see build()): the SPGrid masks must be
// computed before anything else; the hash table and d_memTrunk are allocated
// here and shared (non-owning) with Particles / DomainTransformer / the
// time integrator.
class MPMSimulator {
public:
	MPMSimulator() { _currentFrame = 0; _currentTime = 0.f; _frameRate = 48.f; }
	~MPMSimulator();
	bool build(unsigned int buildtype);
	void MallocDeviceMEM();
	void FreeDeviceMEM();
	void buildModel(const int materialType, const T youngsModulus,
					const T poissonRatio, const T density, const T volume);
	void buildGrid(const int width, const int height, const int depth, const T dc);
	void buildTransformer(const int gridVolume);
	void buildIntegrator(const T dtDefault);

	auto& getTimeIntegratorPtr() { return h_pTimeIntegrator; }
	auto& getGridPtr() { return h_pGrid; }
	auto& getTransformerPtr() { return h_pTrans; }
	Model& getModel(const unsigned int modelId=0) { return h_models[modelId]; }
	auto& getModelParticlePtr(const unsigned int modelId=0) { return getModel(modelId).getParticlesPtr(); }
	auto& getModelMaterialPtr(const unsigned int modelId=0) { return getModel(modelId).getMaterialPtr(); }

	// CFL-limited timestep based on the current maximum particle velocity.
	T computeDt(const T cur, const T next);
	void simulateStick(float* cflTime, float* preTime, float* simuTime);

	std::vector<vector3T>	h_pos;
	unsigned int	numParticle;
	unsigned int firstGroupParticleCount = 0;
private:
	unsigned int			_currentFrame;
	T	        _currentTime;
	T	 _frameRate;
	//MPM
	std::unique_ptr<SPGrid>         h_pGrid;
	std::unique_ptr<DomainTransformer>  h_pTrans;
	std::unique_ptr<MPMTimeIntegrator>  h_pTimeIntegrator;
	std::vector<Model> h_models;
	//HOST
	unsigned long long h_masks[3];
	unsigned int	tableSize;

	std::vector<T>	h_mass;
	std::vector<vector3T>	h_vel;

	//DEVICE
	unsigned long long*	d_masks;
	unsigned long long*	d_keyTable;
	int*	d_valTable;

	// Alternate F/B backing store used by the G2P pointer double buffer.
	T*	d_memTrunk;
	T _dtDefault;
	cudaEvent_t _cflStart;
	cudaEvent_t _cflEnd;
	bool _timingEventsCreated = false;
};

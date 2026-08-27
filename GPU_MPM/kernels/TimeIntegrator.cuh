
#pragma once
#include "core/Setting.h"
#include "core/Models.h"
#include "grid/SPGrid.h"
#include "grid/Transformer.cuh"
#include <math.h>
#include <memory>

class MPMTimeIntegrator {
public:
	MPMTimeIntegrator() {};
	MPMTimeIntegrator(int numParticle, T* dMemTrunk);
	~MPMTimeIntegrator();

	virtual void integrate(float* time1, float* time2, const T dt, Model& model, std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans) = 0;


	void initMatrix(unsigned int num_particle, T* matrix);
	void computeCellIndex(std::unique_ptr<DomainTransformer>& trans, std::unique_ptr<Particles>& particle);
	void transferP2G(const T dt, std::unique_ptr<Particles>& particles, std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans);

	void updateGrid(const T dt, std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans);

	void resolveCollision(std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans);
	void transferG2P(const T dt, std::unique_ptr<Particles>& geometry, std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans);



protected:
	int _numParticle;
	T* d_contribution;
	T* d_memTrunk;
};

class ExplicitTimeIntegrator : public MPMTimeIntegrator {
	friend class MPMSimulator;
public:
	ExplicitTimeIntegrator(int numParticle, T* dMemTrunk);
	~ExplicitTimeIntegrator() {};
	virtual void integrate(float* time1, float* time2,
		const T dt,
		Model& model,
		std::unique_ptr<SPGrid>& grid,
		std::unique_ptr<DomainTransformer>& trans);

	void computeForceCoefficient(Model& model);
	void computeParticlePhase_vol(Model& model);
};


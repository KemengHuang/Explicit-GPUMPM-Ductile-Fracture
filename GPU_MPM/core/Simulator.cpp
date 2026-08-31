#include "core/Simulator.h"
#include "grid/SPGridMask.h"
#include "io/LoadSample.h"
#include "kernels/cuda_tools.h"
#include "kernels/CudaKernelTools.cuh"

MPMSimulator::~MPMSimulator() {
    if (_timingEventsCreated) {
        CUDA_SAFE_CALL(cudaEventDestroy(_cflStart));
        CUDA_SAFE_CALL(cudaEventDestroy(_cflEnd));
    }
    FreeDeviceMEM();
}

void MPMSimulator::MallocDeviceMEM() {
	int ts = tableSize << 6;
	int maxSize = ts > numParticle ? ts : numParticle;
	maxSize = maxSize > space_page_num ? maxSize : space_page_num;
	Allocate_Prefix_Sum_RecursiveMem_Int(maxSize);

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_memTrunk, sizeof(T) * numParticle * (18)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_masks, sizeof(unsigned long long) * Dim));
    CUDA_SAFE_CALL(cudaMemcpy(d_masks, h_masks, sizeof(unsigned long long) * Dim, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_keyTable, sizeof(unsigned long long) * tableSize));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_valTable, sizeof(int) * tableSize));
}

void MPMSimulator::FreeDeviceMEM() {
    CUDA_SAFE_CALL(cudaFree(d_memTrunk));
    CUDA_SAFE_CALL(cudaFree(d_masks));
    CUDA_SAFE_CALL(cudaFree(d_keyTable));
    CUDA_SAFE_CALL(cudaFree(d_valTable));
	Free_Prefix_Sum_RecursiveMem_Int();
}


void MPMSimulator::buildModel(const int materialType, const T youngsModulus,
    const T poissonRatio, const T density, const T volume) {
    auto particleGroup = std::make_unique<Particles>();

    particleGroup->initialize(numParticle, tableSize, h_mass.data(), (h_pos).data(), (h_vel).data(), d_masks,
        d_keyTable, d_valTable, d_memTrunk);

    auto material = std::make_unique<ElasticMaterial>(materialType, youngsModulus, poissonRatio, density, volume);
    h_models.emplace_back(std::make_unique<Model>(std::move(particleGroup), std::move(material)));
}

void MPMSimulator::buildGrid(const int width, const int height, const int depth, const T dc) {
    h_pGrid = std::make_unique<SPGrid>();
    h_pGrid->initialize(d_masks, h_masks, width, height, depth, dc);
    h_pGrid->SPGrid_MEM_Malloc();
}
void MPMSimulator::buildTransformer(const int gridVolume) {
    h_pTrans = std::make_unique<DomainTransformer>();
    h_pTrans->initialize(numParticle, gridVolume, d_masks, h_masks, getModelParticlePtr(0)->cell_id, tableSize, d_keyTable, d_valTable);
    h_pTrans->Transformer_Malloc_MEM();
}

void MPMSimulator::buildIntegrator(const T dtDefault) {
    h_pTimeIntegrator = std::make_unique<ExplicitTimeIntegrator>(numParticle);
    _dtDefault = dtDefault;
    h_pTimeIntegrator->initMatrix(numParticle, getModelParticlePtr()->d_F);
    // APIC requires the affine matrix B to start at zero.
    CUDA_SAFE_CALL(cudaMemset(getModelParticlePtr()->d_B, 0, sizeof(T) * 9 * numParticle));
}


bool MPMSimulator::build(unsigned int buildtype) {
    std::cout << "Scalar precision: " << (sizeof(T) == sizeof(float) ? "float" : "double")
        << " (" << sizeof(T) * 8 << " bit)" << std::endl;
    SPGridMask spgdm;
    spgdm.Cal_Masks();
    spgdm.getMasks(h_masks);

    T totalMass, volume, pMass;
    T dtDefault;

    unsigned int materialType = 1;   // 0 neohookean 1 fixed corotated
    T youngsModulus = 3000.f;
    T poissonRatio = 0.4;
    T density = rateSize*rateSize*rateSize*3.f;
    T totalVolume = 1.f;
    auto assets_path = std::string{ gmpm_ASSETS_DIR };
    if (buildtype == 0) {
        tableSize = 36000 * rateSize * rateSize * rateSize * MEMORY_SCALE;

        Sample sple;
        h_pos = sple.readObj(assets_path + "sample/tube_100.obj");
        numParticle = h_pos.size();
        totalVolume = 0.75f * 0.75f * 0.75f;
        // velocity
        h_vel.resize(numParticle);
        std::fill(h_vel.begin(), h_vel.end(), vector3T{ 0, 0, 0 });

        dtDefault = 1e-4;
    }
    else if (buildtype == 1) {
        youngsModulus = 2e2;
        poissonRatio = 0.4;
        density = 3;
		tableSize = 36000 * rateSize * rateSize * rateSize * MEMORY_SCALE;
        srand(0);
        // position
        unsigned int center[3] = { N / 2,N / 2,N / 2 };
        unsigned int res[3] = { 5 * N / 6, 5 * N / 6, 5 * N / 6 };

        Sample sple;
        std::string fileName = assets_path+"sample/two_dragons.sdf";
        h_pos = sple.Initial_data(center, res, fileName);

        totalVolume = res[0] * res[1] * res[2] * dx * dx * dx;

        numParticle = h_pos.size();

        // velocity
        for (int i = 0; i < numParticle; i++) {
            vector3T vel = { 0.f,0.f,0.f };
            h_vel.push_back(vel);
        }
        int numPartvector3T = 0;
        for (int i = 0; i < numParticle; i++){
            if (h_pos[i].z > center[2] * dx) {
                numPartvector3T++;
            }
        }
        firstGroupParticleCount = numPartvector3T;

        std::cout << "The Number of vector3Ts for the first part:  " << numPartvector3T << std::endl;
        std::cout << "center z:  " << center[2] * dx << std::endl;
        std::vector<vector3T> tmp = h_pos;
        int cubeIndex = 0;
        int baseIndex = numPartvector3T;
        for (int i = 0; i < numParticle; i++) {
            if (tmp[i].z > center[2] * dx) {
                h_pos[cubeIndex] = tmp[i];
                h_vel[cubeIndex++].z = -1.5;
            }
            else {
                h_pos[baseIndex] = tmp[i];
                h_vel[baseIndex++].z = +1.5;
            }
        }

        dtDefault = 1e-4;
    }
    // file
    totalMass = density * totalVolume;
    volume = totalVolume / numParticle;
    pMass = totalMass / numParticle;
    // mass
    h_mass.resize(numParticle);
    for (auto& mass : h_mass) mass = pMass;

    MallocDeviceMEM();
    CUDA_SAFE_CALL(cudaEventCreate(&_cflStart));
    CUDA_SAFE_CALL(cudaEventCreate(&_cflEnd));
    _timingEventsCreated = true;

    buildModel(materialType, youngsModulus, poissonRatio, density, volume);
    buildGrid(N, N, N, dx);

    buildTransformer(N * N * N);
    buildIntegrator(dtDefault);
    return true;
}

T MPMSimulator::computeDt(const T cur, const T next) {
    T dt = _dtDefault, maxVel = 0;

    getModelParticlePtr()->getMaxParticleVel_c(&maxVel);
    maxVel = sqrt(maxVel);

    if (maxVel > 0 && (maxVel = dx * cfl_coefficient / maxVel) < _dtDefault) dt = maxVel;

    return dt;
}

void MPMSimulator::simulateStick(float* cflTime, float* preTime, float* simuTime)
{
	T timeToF = _currentFrame / _frameRate;

	CUDA_SAFE_CALL(cudaEventRecord(_cflStart));
	T dt = computeDt(_currentTime, timeToF);

	CUDA_SAFE_CALL(cudaEventRecord(_cflEnd));
	CUDA_SAFE_CALL(cudaEventSynchronize(_cflEnd));
	CUDA_SAFE_CALL(cudaEventElapsedTime(cflTime, _cflStart, _cflEnd));

	if (dt > 0.f) {
		getTimeIntegratorPtr()->integrate(simuTime, preTime, dt, getModel(0), getGridPtr(), getTransformerPtr());
	}

	_currentFrame++;
}

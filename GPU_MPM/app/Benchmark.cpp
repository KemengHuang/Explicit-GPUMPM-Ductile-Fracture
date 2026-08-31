#include "app/Benchmark.h"

#include "core/Simulator.h"
#include "kernels/cuda_tools.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

void printDeviceStats(const char* name, const T* deviceValues, const size_t count) {
    std::vector<T> values(count);
    CUDA_SAFE_CALL(cudaMemcpy(values.data(), deviceValues, count * sizeof(T), cudaMemcpyDeviceToHost));
    double sum = 0;
    double squaredSum = 0;
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    size_t invalid = 0;
    for (const T value : values) {
        const double converted = static_cast<double>(value);
        if (!std::isfinite(converted)) {
            ++invalid;
            continue;
        }
        sum += converted;
        squaredSum += converted * converted;
        minimum = std::min(minimum, converted);
        maximum = std::max(maximum, converted);
    }
    std::cout << std::setprecision(17)
        << "STATE name=" << name << " count=" << count << " invalid=" << invalid
        << " min=" << minimum << " max=" << maximum
        << " sum=" << sum << " squared_sum=" << squaredSum << std::endl;
}

} // namespace

int runBenchmark(MPMSimulator& simulator, const int steps, const bool diagnose) {
    CUDA_SAFE_CALL(cudaSetDevice(0));
    simulator.build(typem);

    double totalCfl = 0;
    double totalPreprocess = 0;
    double totalSimulation = 0;
    double totalWall = 0;
    for (int i = 0; i < steps; ++i) {
        float stepCfl = 0;
        float stepPreprocess = 0;
        float stepSimulation = 0;
        const auto wallStart = std::chrono::steady_clock::now();
        simulator.simulateStick(&stepCfl, &stepPreprocess, &stepSimulation);
        const double stepWall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wallStart).count();
        totalCfl += stepCfl;
        totalPreprocess += stepPreprocess;
        totalSimulation += stepSimulation;
        totalWall += stepWall;
        if (!diagnose) {
            std::cout << "BENCHMARK_STEP " << i
                << " cfl_ms=" << stepCfl
                << " preprocess_ms=" << stepPreprocess
                << " simulation_ms=" << stepSimulation
                << " wall_ms=" << stepWall
                << " cg_iterations=" << simulator.getTimeIntegratorPtr()->getLastCgIterations()
                << std::endl;
        }
    }

    auto* particles = simulator.getModelParticlePtr(0).get();
    particles->Positions_Back_Host(simulator.h_pos);

    double positionChecksum = 0;
    double positionSquaredChecksum = 0;
    for (const auto& position : simulator.h_pos) {
        const double weightedPosition = static_cast<double>(position.x) +
            3.0 * static_cast<double>(position.y) + 7.0 * static_cast<double>(position.z);
        positionChecksum += weightedPosition;
        positionSquaredChecksum += weightedPosition * weightedPosition;
    }

    const double invSteps = 1.0 / steps;
    std::cout << std::setprecision(17)
        << "BENCHMARK_SUMMARY steps=" << steps
        << " particles=" << simulator.numParticle
        << " avg_cfl_ms=" << totalCfl * invSteps
        << " avg_preprocess_ms=" << totalPreprocess * invSteps
        << " avg_simulation_ms=" << totalSimulation * invSteps
        << " avg_wall_ms=" << totalWall * invSteps
        << " position_checksum=" << positionChecksum
        << " position_squared_checksum=" << positionSquaredChecksum
        << std::endl;

    if (!diagnose)
        return 0;

    const size_t count = particles->_numParticle;
    printDeviceStats("phase", particles->d_phase_C, count);
    printDeviceStats("F", particles->d_F, 9 * count);
    printDeviceStats("B", particles->d_B, 9 * count);
    printDeviceStats("maxPsi", particles->d_maxPsi, count);
    printDeviceStats("g", particles->d_g, count);
    printDeviceStats("alpha", particles->d_alpha, count);
    printDeviceStats("volume", particles->d_vol, count);
    printDeviceStats("FP", particles->d_FP, count);
    printDeviceStats("velocity", reinterpret_cast<const T*>(particles->d_orderedVel), 3 * count);

    std::vector<T> phase(count);
    CUDA_SAFE_CALL(cudaMemcpy(phase.data(), particles->d_phase_C,
        count * sizeof(T), cudaMemcpyDeviceToHost));
    double phasePositionMoment = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& position = simulator.h_pos[i];
        phasePositionMoment += static_cast<double>(phase[i]) *
            (static_cast<double>(position.x) + 3.0 * static_cast<double>(position.y) +
                7.0 * static_cast<double>(position.z));
    }
    std::cout << std::setprecision(17)
        << "STATE_COUPLING phase_position_moment=" << phasePositionMoment;
#if !GMPM_HEADLESS
    std::vector<unsigned int> colors(count);
    CUDA_SAFE_CALL(cudaMemcpy(colors.data(), particles->d_color,
        count * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    size_t colorMismatches = 0;
    for (size_t i = 0; i < count; ++i) {
        const unsigned int expectedColor = (static_cast<unsigned int>(255) << 24) |
            (static_cast<unsigned int>((phase[i] * 0.5f) * 255.0f) << 16) |
            (static_cast<unsigned int>(0.5f * 255.0f) << 8) |
            static_cast<unsigned int>(((1 - phase[i]) * 0.5f) * 255.0f);
        colorMismatches += colors[i] != expectedColor;
    }
    std::cout << " color_mismatches=" << colorMismatches;
#endif
    std::cout << std::endl;

    if (simulator.firstGroupParticleCount == 0 || simulator.firstGroupParticleCount >= count)
        return 0;

    std::vector<vector3T> velocities(count);
    std::vector<int> sortedToOriginal(count);
    std::vector<int> sortedToCurrent(count);
    CUDA_SAFE_CALL(cudaMemcpy(velocities.data(), particles->d_orderedVel,
        count * sizeof(vector3T), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(sortedToOriginal.data(), particles->d_indices,
        count * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(sortedToCurrent.data(), particles->d_indexTrans,
        count * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> originalByCurrent(count, -1);
    for (size_t sorted = 0; sorted < count; ++sorted) {
        const int current = sortedToCurrent[sorted];
        if (current >= 0 && static_cast<size_t>(current) < count)
            originalByCurrent[current] = sortedToOriginal[sorted];
    }

    double groupZ[2] = { 0, 0 };
    double groupVz[2] = { 0, 0 };
    size_t groupCount[2] = { 0, 0 };
    size_t invalidMapping = 0;
    for (size_t current = 0; current < count; ++current) {
        const int original = originalByCurrent[current];
        if (original < 0) {
            ++invalidMapping;
            continue;
        }
        const int group = static_cast<unsigned int>(original) < simulator.firstGroupParticleCount ? 0 : 1;
        groupZ[group] += static_cast<double>(simulator.h_pos[current].z);
        groupVz[group] += static_cast<double>(velocities[current].z);
        ++groupCount[group];
    }
    for (int group = 0; group < 2; ++group) {
        groupZ[group] /= groupCount[group];
        groupVz[group] /= groupCount[group];
    }
    std::cout << std::setprecision(17)
        << "COLLISION group0_count=" << groupCount[0]
        << " group1_count=" << groupCount[1]
        << " invalid_mapping=" << invalidMapping
        << " mean_z0=" << groupZ[0] << " mean_z1=" << groupZ[1]
        << " separation=" << groupZ[0] - groupZ[1]
        << " mean_vz0=" << groupVz[0] << " mean_vz1=" << groupVz[1]
        << " relative_vz=" << groupVz[0] - groupVz[1] << std::endl;
    return 0;
}

#include "app/Benchmark.h"
#include "core/Simulator.h"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    int steps = 500;
    bool diagnose = false;

    if (argc != 1) {
        if (argc != 3 || (std::string(argv[1]) != "--benchmark" &&
            std::string(argv[1]) != "--diagnose" && std::string(argv[1]) != "--steps")) {
            std::cerr << "usage: gmpm [--benchmark|--diagnose|--steps] <positive steps>" << std::endl;
            return 1;
        }
        steps = std::atoi(argv[2]);
        diagnose = std::string(argv[1]) == "--diagnose";
    }

    if (steps <= 0) {
        std::cerr << "step count must be a positive integer" << std::endl;
        return 1;
    }

    MPMSimulator simulator;
    return runBenchmark(simulator, steps, diagnose);
}

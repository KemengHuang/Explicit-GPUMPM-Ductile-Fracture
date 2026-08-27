#pragma once
#include "core/Setting.h"
#include <memory>
#include "core/Materials.h"
#include "core/Particles.cuh"

// A Model bundles one particle group with the material it is made of.
class Model {
public:
    Model() {};

    auto& getParticlesPtr() {
        return _particle;
    }
    auto& getMaterialPtr() {
        return _material;
    }

    Model(std::unique_ptr<Model> model) :
        _particle(std::move(model->getParticlesPtr())), _material(std::move(model->getMaterialPtr())) {}

    Model(std::unique_ptr<Particles> particle, std::unique_ptr<Material> material) :
        _particle(std::move(particle)), _material(std::move(material)) {}

private:
    std::unique_ptr<Particles>  _particle;
    std::unique_ptr<Material>   _material;
};

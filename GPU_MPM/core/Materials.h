#pragma once
#include "core/Setting.h"

class Material {
public:
    Material() {};
    int getMaterialType() {
        return _materialType;
    }
protected:
    int _materialType;
};

// Parameter container for the constitutive models; the actual stress
// computation happens on the device (kernels/ExplicitTimeIntegrator.cu).
class ElasticMaterial : public Material {
public:
    ElasticMaterial() = delete;
    ElasticMaterial(int materialType, T ym, T pr, T d, T vol);
    T   _youngsModulus, _poissonRatio, _density;
    T   _lambda, _mu, _volume;
    T   _kappa;
    T   parabolic_M;  // mass coefficient of the phase-field Poisson equation
};

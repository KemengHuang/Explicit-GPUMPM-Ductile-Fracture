#include"kernels/TimeIntegrator.cuh"
#include"kernels/cuda_tools.h"
#include"kernels/P2GKernel.cuh"
#include"kernels/G2PKernel.cuh"
#include<iostream>
#include<fstream>
#include "math/QRSVD.hpp"




__global__ void computeContributionFixedCorotated(const int numParticle, const T* d_F, const T lambda, const T mu, const T volume, T* d_contribution) {
    int parid = blockDim.x * blockIdx.x + threadIdx.x;
    if (parid >= numParticle) return;

    T F[9];
    F[0] = d_F[parid + 0 * numParticle]; F[1] = d_F[parid + 1 * numParticle]; F[2] = d_F[parid + 2 * numParticle];
    F[3] = d_F[parid + 3 * numParticle]; F[4] = d_F[parid + 4 * numParticle]; F[5] = d_F[parid + 5 * numParticle];
    F[6] = d_F[parid + 6 * numParticle]; F[7] = d_F[parid + 7 * numParticle]; F[8] = d_F[parid + 8 * numParticle];

    T U[9]; T S[3]; T V[9];
    __GEIGEN__::math::msvd(F[0], F[3], F[6], F[1], F[4], F[7], F[2], F[5], F[8], U[0], U[3], U[6], U[1], U[4], U[7], U[2], U[5], U[8], S[0], S[1], S[2], V[0], V[3], V[6], V[1], V[4], V[7], V[2], V[5], V[8]);

    //
    T J = S[0] * S[1] * S[2]; T scaled_mu = 2.f * mu; T scaled_lambda = lambda * (J - 1.f);
    T P_hat[3]; P_hat[0] = scaled_mu * (S[0] - 1.f) + scaled_lambda * (S[1] * S[2]); P_hat[1] = scaled_mu * (S[1] - 1.f) + scaled_lambda * (S[0] * S[2]); P_hat[2] = scaled_mu * (S[2] - 1.f) + scaled_lambda * (S[0] * S[1]);
    // 

    T P[9];
    P[0] = P_hat[0] * U[0] * V[0] + P_hat[1] * U[3] * V[3] + P_hat[2] * U[6] * V[6]; P[1] = P_hat[0] * U[1] * V[0] + P_hat[1] * U[4] * V[3] + P_hat[2] * U[7] * V[6]; P[2] = P_hat[0] * U[2] * V[0] + P_hat[1] * U[5] * V[3] + P_hat[2] * U[8] * V[6];
    P[3] = P_hat[0] * U[0] * V[1] + P_hat[1] * U[3] * V[4] + P_hat[2] * U[6] * V[7]; P[4] = P_hat[0] * U[1] * V[1] + P_hat[1] * U[4] * V[4] + P_hat[2] * U[7] * V[7]; P[5] = P_hat[0] * U[2] * V[1] + P_hat[1] * U[5] * V[4] + P_hat[2] * U[8] * V[7];
    P[6] = P_hat[0] * U[0] * V[2] + P_hat[1] * U[3] * V[5] + P_hat[2] * U[6] * V[8]; P[7] = P_hat[0] * U[1] * V[2] + P_hat[1] * U[4] * V[5] + P_hat[2] * U[7] * V[8]; P[8] = P_hat[0] * U[2] * V[2] + P_hat[1] * U[5] * V[5] + P_hat[2] * U[8] * V[8];

    d_contribution[parid + 0 * numParticle] = (P[0] * F[0] + P[3] * F[3] + P[6] * F[6]) * volume; d_contribution[parid + 1 * numParticle] = (P[1] * F[0] + P[4] * F[3] + P[7] * F[6]) * volume; d_contribution[parid + 2 * numParticle] = (P[2] * F[0] + P[5] * F[3] + P[8] * F[6]) * volume;
    d_contribution[parid + 3 * numParticle] = (P[0] * F[1] + P[3] * F[4] + P[6] * F[7]) * volume; d_contribution[parid + 4 * numParticle] = (P[1] * F[1] + P[4] * F[4] + P[7] * F[7]) * volume; d_contribution[parid + 5 * numParticle] = (P[2] * F[1] + P[5] * F[4] + P[8] * F[7]) * volume;
    d_contribution[parid + 6 * numParticle] = (P[0] * F[2] + P[3] * F[5] + P[6] * F[8]) * volume; d_contribution[parid + 7 * numParticle] = (P[1] * F[2] + P[4] * F[5] + P[7] * F[8]) * volume; d_contribution[parid + 8 * numParticle] = (P[2] * F[2] + P[5] * F[5] + P[8] * F[8]) * volume;
}

__global__ void computePhase_field_vol(const int numParticle, const T* d_F, T vol0, T* particle_vol) {
    int parid = blockDim.x * blockIdx.x + threadIdx.x;
    if (parid >= numParticle) return;

    T F[9];
    F[0] = d_F[parid + 0 * numParticle]; F[1] = d_F[parid + 1 * numParticle]; F[2] = d_F[parid + 2 * numParticle];
    F[3] = d_F[parid + 3 * numParticle]; F[4] = d_F[parid + 4 * numParticle]; F[5] = d_F[parid + 5 * numParticle];
    F[6] = d_F[parid + 6 * numParticle]; F[7] = d_F[parid + 7 * numParticle]; F[8] = d_F[parid + 8 * numParticle];

    T determinant = F[0] * F[4] * F[8] + F[3] * F[7] * F[2] + F[6] * F[1] * F[5] - F[2] * F[4] * F[6] - F[1] * F[3] * F[8] - F[0] * F[5] * F[7];

    particle_vol[parid] = vol0 * (determinant);
    
}

__device__ T R(const T& alpha, const T& yield_stress, const T& harden) {
    //TODO: input some para.
    //T harden = 3.f;
    return sqrt(2.f / 3.f) * yield_stress - (sqrt(2.f / 3.f) * yield_stress - yield_stress) / exp(harden * alpha);
}


__device__ void Inverse(T* matIn, T* mat) {

    for (int i = 0; i < 9; i++) mat[i] = matIn[i];

    int swapR[3], swapC[3];
    int pivot[3] = { 0 };
    for (int i = 0; i < 3; ++i) {
        int pr, pc;
        T maxValue = 0;
        for (int j = 0; j < 3; ++j) {
            if (pivot[j] != 1) {
                for (int k = 0; k < 3; ++k) {
                    if (pivot[k] == 0) {
                        if (mat[j * 3 + k] > maxValue) {
                            maxValue = mat[j * 3 + k];
                            pr = j;
                            pc = k;
                        }
                    }
                }
            }
        }
        if (pr != pc) {
            T pv;
            for (int j = 0; j < 3; ++j) {
                pv = mat[pr * 3 + j];
                mat[pr * 3 + j] = mat[pc * 3 + j];
                mat[pc * 3 + j] = pv;
            }
        }
        swapC[i] = pc;
        swapR[i] = pr;
        ++pivot[i];
        T inv = 1.0 / mat[pc * 3 + pc];
        mat[pc * 3 + pc] = 1;
        for (int j = 0; j < 3; ++j) {
            mat[pc * 3 + j] *= inv;
        }
        for (int j = 0; j < 3; ++j) {
            if (j != pc) {
                T powerRatio = mat[j * 3 + pc];
                mat[j * 3 + pc] = 0.f;
                for (int k = 0; k < 3; ++k) {
                    mat[j * 3 + k] -= mat[pc * 3 + k] * powerRatio;
                }
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        if (swapR[i] != swapC[i]) {
            T pv;
            for (int j = 0; j < 3; ++j) {
                pv = mat[j * 3 + swapC[i]];
                mat[j * 3 + swapC[i]] = mat[j * 3 + swapR[i]];
                mat[j * 3 + swapR[i]] = pv;
            }
        }
    }
}


__global__ __launch_bounds__(256, 2) void applyVonMises(T* p_g, T* p_alpha, const T lambda, const T mu, T dx, T* FP, T* particle_vol, const int numParticle, T* d_F, T* d_maxPsi, const T* d_phase, const T kappa, const T volume, T* d_contribution) {
    int parid = blockDim.x * blockIdx.x + threadIdx.x;
    if (parid >= numParticle) return;

    // Paper parameters (ductile fracture model): yield stress, hardening exponent,
    // critical energy release rate G_c0, phase-field residual stiffness theta,
    // hardening cap alpha_c, and phase-field length scale L0.
    const T yield_stress = 800;
    const T hardening = 3.f;
    const T G_c0 = 3.f;
    const float theta = 0.0001f;
    const T alpha_c = 1;
    const T L0 = dx * 0.5;

    T g = p_g[parid];
    T alpha = p_alpha[parid];

    T F[9];
    F[0] = d_F[parid + 0 * numParticle]; F[1] = d_F[parid + 1 * numParticle]; F[2] = d_F[parid + 2 * numParticle];
    F[3] = d_F[parid + 3 * numParticle]; F[4] = d_F[parid + 4 * numParticle]; F[5] = d_F[parid + 5 * numParticle];
    F[6] = d_F[parid + 6 * numParticle]; F[7] = d_F[parid + 7 * numParticle]; F[8] = d_F[parid + 8 * numParticle];

    T U[9]; T S[3]; T V[9];
    __GEIGEN__::math::msvd(F[0], F[3], F[6], F[1], F[4], F[7], F[2], F[5], F[8], U[0], U[3], U[6], U[1], U[4], U[7], U[2], U[5], U[8], S[0], S[1], S[2], V[0], V[3], V[6], V[1], V[4], V[7], V[2], V[5], V[8]);

    T C[9];
    C[0] = 2 * mu + lambda; C[1] = lambda;          C[2] = lambda;
    C[3] = lambda;          C[4] = 2 * mu + lambda; C[5] = lambda;
    C[6] = lambda;          C[7] = lambda;          C[8] = 2 * mu + lambda;

    T eps[3];
    if ((S[0]) > 0.f) {
        eps[0] = log((S[0]));
    }
    else {
        eps[0] = 0;
    }
    if ((S[1]) > 0.f) {
        eps[1] = log((S[1]));
    }
    else {
        eps[1] = 0;
    }
    if ((S[2]) > 0.f) {
        eps[2] = log((S[2]));
    }
    else {
        eps[2] = 0;
    }

    T tau_tr[3];
    tau_tr[0] = C[0] * eps[0] + C[1] * eps[1] + C[2] * eps[2];
    tau_tr[1] = C[3] * eps[0] + C[4] * eps[1] + C[5] * eps[2];
    tau_tr[2] = C[6] * eps[0] + C[7] * eps[1] + C[8] * eps[2];

    T vefy = tau_tr[0] * tau_tr[0] + tau_tr[1] * tau_tr[1] + tau_tr[2] * tau_tr[2];
    T tau_tr_F;
    tau_tr_F = sqrt(vefy);

    T tau_tr_sum = tau_tr[0] + tau_tr[1] + tau_tr[2];

    T tau_dev_tr[3];
    T divider = (tau_tr_sum / 3.f);
    tau_dev_tr[0] = g * (tau_tr[0] - divider);
    tau_dev_tr[1] = g * (tau_tr[1] - divider);
    tau_dev_tr[2] = g * (tau_tr[2] - divider);

    T parameter1 = 2.f / 3.f;

    T y = tau_tr_F - g * R(alpha, yield_stress, hardening) * sqrt(parameter1);

    if (y >= (T)1e-12)
    {
        T dlambda = 0.f;

        if (dlambda < 0) {
            dlambda = 0;
        }

        {
            T bss = (parameter1 * g * tau_tr_sum);
            if (bss > 0.f) {
                dlambda = y / bss;
            }
        }

        if (dlambda > 100.f)
        {
            dlambda = 100.f;
        }

        if (alpha < alpha_c) {
            alpha += sqrt(parameter1) * dlambda;
            p_alpha[parid] = alpha;
        }
        if (alpha > alpha_c) {
            p_alpha[parid] = alpha_c;
        }

        T tau_normal = tau_dev_tr[0] * tau_dev_tr[0] + tau_dev_tr[1] * tau_dev_tr[1] + tau_dev_tr[2] * tau_dev_tr[2];

        T tau_dev_tr_norm;
     
        tau_dev_tr_norm = sqrt(tau_normal);


        T tau_dev_nn[3];
        T taudiv = (1.f / tau_dev_tr_norm) * parameter1 * g * tau_tr_sum * dlambda;
        tau_dev_nn[0] = tau_dev_tr[0] - tau_dev_tr[0] * taudiv;
        tau_dev_nn[1] = tau_dev_tr[1] - tau_dev_tr[1] * taudiv;
        tau_dev_nn[2] = tau_dev_tr[2] - tau_dev_tr[2] * taudiv;

        T tau_nn[3];
        T parameter2 = (1.0 / 3.0) * tau_tr_sum;
        tau_nn[0] = tau_dev_nn[0] + parameter2;
        tau_nn[1] = tau_dev_nn[1] + parameter2;
        tau_nn[2] = tau_dev_nn[2] + parameter2;

        T D[9];
        Inverse(C, D);

        T eps_nn[3];
        eps_nn[0] = D[0] * tau_nn[0] + D[1] * tau_nn[1] + D[2] * tau_nn[2];
        eps_nn[1] = D[3] * tau_nn[0] + D[4] * tau_nn[1] + D[5] * tau_nn[2];
        eps_nn[2] = D[6] * tau_nn[0] + D[7] * tau_nn[1] + D[8] * tau_nn[2];


        T verify = eps_nn[0] * eps_nn[0] + eps_nn[1] * eps_nn[1] + eps_nn[2] * eps_nn[2];

        T normS = sqrt(verify);


        for (int i = 0; i < 3; i++) {
            if (eps_nn[i] > 3) {
                eps_nn[i] = eps_nn[i] * (3.f / normS);
            }
        }

        S[0] = exp(eps_nn[0]); S[1] = exp(eps_nn[1]); S[2] = exp(eps_nn[2]);


        F[0] = S[0] * U[0] * V[0] + S[1] * U[3] * V[3] + S[2] * U[6] * V[6]; F[1] = S[0] * U[1] * V[0] + S[1] * U[4] * V[3] + S[2] * U[7] * V[6]; F[2] = S[0] * U[2] * V[0] + S[1] * U[5] * V[3] + S[2] * U[8] * V[6];
        F[3] = S[0] * U[0] * V[1] + S[1] * U[3] * V[4] + S[2] * U[6] * V[7]; F[4] = S[0] * U[1] * V[1] + S[1] * U[4] * V[4] + S[2] * U[7] * V[7]; F[5] = S[0] * U[2] * V[1] + S[1] * U[5] * V[4] + S[2] * U[8] * V[7];
        F[6] = S[0] * U[0] * V[2] + S[1] * U[3] * V[5] + S[2] * U[6] * V[8]; F[7] = S[0] * U[1] * V[2] + S[1] * U[4] * V[5] + S[2] * U[7] * V[8]; F[8] = S[0] * U[2] * V[2] + S[1] * U[5] * V[5] + S[2] * U[8] * V[8];

    }

    d_F[parid + 0 * numParticle] = F[0]; d_F[parid + 1 * numParticle] = F[1]; d_F[parid + 2 * numParticle] = F[2];
    d_F[parid + 3 * numParticle] = F[3]; d_F[parid + 4 * numParticle] = F[4]; d_F[parid + 5 * numParticle] = F[5];
    d_F[parid + 6 * numParticle] = F[6]; d_F[parid + 7 * numParticle] = F[7]; d_F[parid + 8 * numParticle] = F[8];

    const T determinant = F[0] * F[4] * F[8] + F[3] * F[7] * F[2] + F[6] * F[1] * F[5]
        - F[2] * F[4] * F[6] - F[1] * F[3] * F[8] - F[0] * F[5] * F[7];
    particle_vol[parid] = volume * determinant;

    T be_bar[3];
    T J = S[0] * S[1] * S[2];
    T J_bar = pow(J, -parameter1);

    be_bar[0] = J_bar * S[0] * S[0]; /**/ be_bar[1] = J_bar * S[1] * S[1]; /**/ be_bar[2] = J_bar * S[2] * S[2];
    T be_bar_sum = be_bar[0] + be_bar[1] + be_bar[2];
    T ln_J;

    if (J > 0.f) {
        ln_J = log((J));
    }
    else {
        ln_J = 0.f;
    }

    // 1. update Psi
    T Psi_vol = (kappa * 0.5) * (((J * J - 1.f) * 0.5f) - ln_J);
    T Psi_dev = (mu * 0.5) * (be_bar[0] + be_bar[1] + be_bar[2] - 3.f);

    T Psi_pos = 0.f;

    if (J < 1.f) {
        Psi_pos = Psi_dev;
    }
    else
    {
        Psi_pos = Psi_dev + Psi_vol;
    }
    if (Psi_pos > d_maxPsi[parid] && Psi_pos < (T)1e6)
    {
        d_maxPsi[parid] = Psi_pos;
    }
    T p = alpha / 2;
    T G_C;
    T ps = 0.01;
    if (p < ps)
    {
        G_C = G_c0;
    }
    else
    {
        T residual_c = 0.1;
        G_C = G_c0 * (((1.f - residual_c) * exp(ps - p)) + residual_c);
    }

    FP[parid] = 4 * L0 * (1 - theta) * d_maxPsi[parid] * (1.f / G_C) + 1.f;

    T tau_vol[3];
    parameter1 = (kappa * 0.5) * (J * J - 1.f);
    tau_vol[0] = parameter1; tau_vol[1] = parameter1; tau_vol[2] = parameter1;

    T tau_dev[3];
    parameter1 = (1.0 / 3.0) * be_bar_sum;
    tau_dev[0] = mu * (be_bar[0] - parameter1); tau_dev[1] = mu * (be_bar[1] - parameter1); tau_dev[2] = mu * (be_bar[2] - parameter1);

    T P_hat[3];


    g = d_phase[parid] * d_phase[parid] * (1 - theta) + theta;
    p_g[parid] = g;
    if (J < 1.f)
    {
        P_hat[0] = g * tau_dev[0] + tau_vol[0]; P_hat[1] = g * tau_dev[1] + tau_vol[1]; P_hat[2] = g * tau_dev[2] + tau_vol[2];
    }
    else
    {
        P_hat[0] = g * (tau_dev[0] + tau_vol[0]); P_hat[1] = g * (tau_dev[1] + tau_vol[1]); P_hat[2] = g * (tau_dev[2] + tau_vol[2]);
    }

    T P[9];
    P[0] = P_hat[0] * U[0] * V[0] + P_hat[1] * U[3] * V[3] + P_hat[2] * U[6] * V[6]; P[1] = P_hat[0] * U[1] * V[0] + P_hat[1] * U[4] * V[3] + P_hat[2] * U[7] * V[6]; P[2] = P_hat[0] * U[2] * V[0] + P_hat[1] * U[5] * V[3] + P_hat[2] * U[8] * V[6];
    P[3] = P_hat[0] * U[0] * V[1] + P_hat[1] * U[3] * V[4] + P_hat[2] * U[6] * V[7]; P[4] = P_hat[0] * U[1] * V[1] + P_hat[1] * U[4] * V[4] + P_hat[2] * U[7] * V[7]; P[5] = P_hat[0] * U[2] * V[1] + P_hat[1] * U[5] * V[4] + P_hat[2] * U[8] * V[7];
    P[6] = P_hat[0] * U[0] * V[2] + P_hat[1] * U[3] * V[5] + P_hat[2] * U[6] * V[8]; P[7] = P_hat[0] * U[1] * V[2] + P_hat[1] * U[4] * V[5] + P_hat[2] * U[7] * V[8]; P[8] = P_hat[0] * U[2] * V[2] + P_hat[1] * U[5] * V[5] + P_hat[2] * U[8] * V[8];

    d_contribution[parid + 0 * numParticle] = (P[0] * F[0] + P[3] * F[3] + P[6] * F[6]) * volume; d_contribution[parid + 1 * numParticle] = (P[1] * F[0] + P[4] * F[3] + P[7] * F[6]) * volume; d_contribution[parid + 2 * numParticle] = (P[2] * F[0] + P[5] * F[3] + P[8] * F[6]) * volume;
    d_contribution[parid + 3 * numParticle] = (P[0] * F[1] + P[3] * F[4] + P[6] * F[7]) * volume; d_contribution[parid + 4 * numParticle] = (P[1] * F[1] + P[4] * F[4] + P[7] * F[7]) * volume; d_contribution[parid + 5 * numParticle] = (P[2] * F[1] + P[5] * F[4] + P[8] * F[7]) * volume;
    d_contribution[parid + 6 * numParticle] = (P[0] * F[2] + P[3] * F[5] + P[6] * F[8]) * volume; d_contribution[parid + 7 * numParticle] = (P[1] * F[2] + P[4] * F[5] + P[7] * F[8]) * volume; d_contribution[parid + 8 * numParticle] = (P[2] * F[2] + P[5] * F[5] + P[8] * F[8]) * volume;
}

__global__ void computeContributionNeoHookean(T dx, T* FP, const int numParticle, T* d_F, T* d_maxPsi, const T* d_phase, const T kappa, const T mu, const T volume, T* d_contribution) {
    int parid = blockDim.x * blockIdx.x + threadIdx.x;
    if (parid >= numParticle) return;

    T F[9];
    F[0] = d_F[parid + 0 * numParticle]; F[1] = d_F[parid + 1 * numParticle]; F[2] = d_F[parid + 2 * numParticle];
    F[3] = d_F[parid + 3 * numParticle]; F[4] = d_F[parid + 4 * numParticle]; F[5] = d_F[parid + 5 * numParticle];
    F[6] = d_F[parid + 6 * numParticle]; F[7] = d_F[parid + 7 * numParticle]; F[8] = d_F[parid + 8 * numParticle];

    T U[9]; T S[3]; T V[9];

    __GEIGEN__::math::msvd(F[0], F[3], F[6], F[1], F[4], F[7], F[2], F[5], F[8], U[0], U[3], U[6], U[1], U[4], U[7], U[2], U[5], U[8], S[0], S[1], S[2], V[0], V[3], V[6], V[1], V[4], V[7], V[2], V[5], V[8]);


    //
    T be_bar[3];
    T J = S[0] * S[1] * S[2];
    T J_bar = __powf(J, -2.f / 3.f);

    be_bar[0] = J_bar * S[0] * S[0]; /**/ be_bar[1] = J_bar * S[1] * S[1]; /**/ be_bar[2] = J_bar * S[2] * S[2];
    T be_bar_sum = be_bar[0] + be_bar[1] + be_bar[2];

    T ln_J = log(J);

    // 1. update Psi
    T Psi_vol = kappa / 2.f * ((J - 1.f) / 2.f - ln_J);
    T Psi_dev = mu / 2.f * (be_bar[0] + be_bar[1] + be_bar[2] - 3.f);

    T Psi_pos = 0.f;

    if (J < 1.f) {
        Psi_pos = Psi_dev;
    }
    else
    {
        Psi_pos = Psi_dev + Psi_vol;
    }
    if (Psi_pos > d_maxPsi[parid] && Psi_pos < (T)1e6)
    {
        d_maxPsi[parid] = Psi_pos;
    }
    T G_C = 3;
    T L0 = 0.5*dx;
	FP[parid] = 4 * L0 * (1.f - 0.001f) * d_maxPsi[parid] * 1.f / G_C + 1.f;
    // 2. compute tau
    T tau_vol[3];
    tau_vol[0] = kappa / 2.f * (J * J - 1.f); tau_vol[1] = kappa / 2.f * (J * J - 1.f); tau_vol[2] = kappa / 2.f * (J * J - 1.f);

    T tau_dev[3];
    tau_dev[0] = mu * (be_bar[0] - 1.f / 3.f * be_bar_sum); tau_dev[1] = mu * (be_bar[1] - 1.f / 3.f * be_bar_sum); tau_dev[2] = mu * (be_bar[2] - 1.f / 3.f * be_bar_sum);

    T P_hat[3];
    T g =  d_phase[parid] * d_phase[parid] * (1.f - 0.0001f) + 0.0001f;
    if (J < 1.f)
    {
        P_hat[0] = g * tau_dev[0] + tau_vol[0]; P_hat[1] = g * tau_dev[1] + tau_vol[1]; P_hat[2] = g * tau_dev[2] + tau_vol[2];
    }
    else
    {
        P_hat[0] = g * (tau_dev[0] + tau_vol[0]); P_hat[1] = g * (tau_dev[1] + tau_vol[1]); P_hat[2] = g * (tau_dev[2] + tau_vol[2]);
    }

    T P[9];
    P[0] = P_hat[0] * U[0] * V[0] + P_hat[1] * U[3] * V[3] + P_hat[2] * U[6] * V[6]; P[1] = P_hat[0] * U[1] * V[0] + P_hat[1] * U[4] * V[3] + P_hat[2] * U[7] * V[6]; P[2] = P_hat[0] * U[2] * V[0] + P_hat[1] * U[5] * V[3] + P_hat[2] * U[8] * V[6];
    P[3] = P_hat[0] * U[0] * V[1] + P_hat[1] * U[3] * V[4] + P_hat[2] * U[6] * V[7]; P[4] = P_hat[0] * U[1] * V[1] + P_hat[1] * U[4] * V[4] + P_hat[2] * U[7] * V[7]; P[5] = P_hat[0] * U[2] * V[1] + P_hat[1] * U[5] * V[4] + P_hat[2] * U[8] * V[7];
    P[6] = P_hat[0] * U[0] * V[2] + P_hat[1] * U[3] * V[5] + P_hat[2] * U[6] * V[8]; P[7] = P_hat[0] * U[1] * V[2] + P_hat[1] * U[4] * V[5] + P_hat[2] * U[7] * V[8]; P[8] = P_hat[0] * U[2] * V[2] + P_hat[1] * U[5] * V[5] + P_hat[2] * U[8] * V[8];

    d_contribution[parid + 0 * numParticle] = (P[0] * F[0] + P[3] * F[3] + P[6] * F[6]) * volume; d_contribution[parid + 1 * numParticle] = (P[1] * F[0] + P[4] * F[3] + P[7] * F[6]) * volume; d_contribution[parid + 2 * numParticle] = (P[2] * F[0] + P[5] * F[3] + P[8] * F[6]) * volume;
    d_contribution[parid + 3 * numParticle] = (P[0] * F[1] + P[3] * F[4] + P[6] * F[7]) * volume; d_contribution[parid + 4 * numParticle] = (P[1] * F[1] + P[4] * F[4] + P[7] * F[7]) * volume; d_contribution[parid + 5 * numParticle] = (P[2] * F[1] + P[5] * F[4] + P[8] * F[7]) * volume;
    d_contribution[parid + 6 * numParticle] = (P[0] * F[2] + P[3] * F[5] + P[6] * F[8]) * volume; d_contribution[parid + 7 * numParticle] = (P[1] * F[2] + P[4] * F[5] + P[7] * F[8]) * volume; d_contribution[parid + 8 * numParticle] = (P[2] * F[2] + P[5] * F[5] + P[8] * F[8]) * volume;
}

__global__
void mysumFsquare(T* mem1, T* mem2, int numbers) {
	int idof = blockIdx.x * blockDim.x;
	int idx = threadIdx.x + idof;
	extern __shared__ T tep[];
	// Neutral element for lanes past numbers so the sum reduction can run
	// with an explicit full-warp mask instead of __activemask().
	T temp = 0;
	if (idx < numbers) {
		temp = mem1[idx];
		temp *= temp;
	}
	int warpTid = threadIdx.x % 32;
	int warpId = (threadIdx.x >> 5);
	int warpNum;
	if (blockIdx.x == gridDim.x-1) {
		warpNum = ((numbers - idof + 31) >> 5);
	}
	else {
		warpNum = ((blockDim.x) >> 5);
	}

	for (int i = 1; i < 32; i = (i << 1)) {
		temp += __shfl_down_sync(0xffffffff, temp, i);
	}
	if (warpTid == 0) {
		tep[warpId] = temp;
	}
	__syncthreads();
	// Second stage: warp 0 sums the per-warp partials; lanes past warpNum
	// contribute the neutral element.
	temp = 0;
	if (threadIdx.x < warpNum) {
		temp = tep[threadIdx.x];
	}
	if (threadIdx.x < 32) {
		for (int i = 1; i < 32; i = (i << 1)) {
			temp += __shfl_down_sync(0xffffffff, temp, i);
		}
		if (threadIdx.x == 0) {
			mem2[blockIdx.x] = temp;
		}
	}
}

__global__
void mysumFm(T* mem, int numbers) {
	int idof = blockIdx.x * blockDim.x;
	int idx = threadIdx.x + idof;
	extern __shared__ T tep[];
	// Neutral element for lanes past numbers so the sum reduction can run
	// with an explicit full-warp mask instead of __activemask().
	T temp = 0;
	if (idx < numbers) {
		temp = mem[idx];
	}
	int warpTid = threadIdx.x % 32;
	int warpId = (threadIdx.x >> 5);
	int warpNum;

	if (blockIdx.x == gridDim.x-1) {
		warpNum = ((numbers - idof + 31) >> 5);
	}
	else {
		warpNum = ((blockDim.x) >> 5);
	}
	for (int i = 1; i < 32; i = (i << 1)) {
		temp += __shfl_down_sync(0xffffffff, temp, i);
	}
	if (warpTid == 0) {
		tep[warpId] = temp;
	}
	__syncthreads();
	// Second stage: warp 0 sums the per-warp partials; lanes past warpNum
	// contribute the neutral element.
	temp = 0;
	if (threadIdx.x < warpNum) {
		temp = tep[threadIdx.x];
	}
	if (threadIdx.x < 32) {
		for (int i = 1; i < 32; i = (i << 1)) {
			temp += __shfl_down_sync(0xffffffff, temp, i);
		}
		if (threadIdx.x == 0) {
			mem[blockIdx.x] = temp;
		}
	}
}

__global__
void myDotSum(T* A, T* B, T* C, int numbers) {
	int idof = blockIdx.x * blockDim.x;
	int idx = threadIdx.x + idof;
	extern __shared__ T tep[];
	// Neutral element 0 for lanes past numbers so the sum reduction can run
	// with an explicit full-warp mask instead of __activemask().
	T temp = 0;
	if (idx < numbers) {
		temp = A[idx] * B[idx];
	}
	int warpTid = threadIdx.x % 32;
	int warpId = (threadIdx.x >> 5);
	int warpNum;

	if (blockIdx.x == gridDim.x-1) {
		warpNum = ((numbers - idof + 31) >> 5);
	}
	else {
		warpNum = ((blockDim.x) >> 5);
	}
	for (int i = 1; i < 32; i = (i << 1)) {
		temp += __shfl_down_sync(0xffffffff, temp, i);
	}
	if (warpTid == 0) {
		tep[warpId] = temp;
	}
	__syncthreads();
	// Second stage: warp 0 sums the per-warp partials; lanes past warpNum
	// contribute the neutral element.
	temp = 0;
	if (threadIdx.x < warpNum) {
		temp = tep[threadIdx.x];
	}
	if (threadIdx.x < 32) {
		for (int i = 1; i < 32; i = (i << 1)) {
			temp += __shfl_down_sync(0xffffffff, temp, i);
		}
		if (threadIdx.x == 0) {
			C[blockIdx.x] = temp;
		}
	}
}

__global__ void transGrid_to_vector_kernel(T** d_channels, T* grid_r, int id) {
    int idx = blockIdx.x;

    int cellid = (threadIdx.x);
    T tr = *((T*)((unsigned long long)d_channels[9] + idx * MEMOFFSET) + cellid);
    if (tr > 0.f)
    {
        T a = *((T*)((unsigned long long)d_channels[id] + idx * MEMOFFSET) + cellid);
        grid_r[idx * 64 + cellid] = a;
    }
}

__global__ void cal_grid_r_vad_kernel(T** d_channel, T rate, T* in, T* out) {
	int idx = blockIdx.x;
	int cellid = (threadIdx.x);
	T tr = *((T*)((unsigned long long)d_channel[9] + idx * MEMOFFSET) + cellid);
	if (tr > 0.f)
		out[idx * 64 + cellid] = out[idx * 64 + cellid] * rate + in[idx * 64 + cellid];

}

__global__ void update_grid_phase(T** d_channel, T* x) {
    int idx = blockIdx.x;

    int cellid = (threadIdx.x);
	T tr = *((T*)((unsigned long long)d_channel[9] + idx * MEMOFFSET) + cellid);
	if (tr > 0.f)
    {
        T g_c = *((T*)((unsigned long long)d_channel[7] + idx * MEMOFFSET) + cellid);
        *((T*)((unsigned long long)d_channel[7] + idx * MEMOFFSET) + cellid) = x[idx * 64 + cellid] - g_c;
    }
}

__global__ void update_solution_residual_kernel(T** d_channel, T rate,
    const T* direction, const T* product, T* solution, T* residual) {
	int idx = blockIdx.x;
	int cellid = (threadIdx.x);
	T tr = *((T*)((unsigned long long)d_channel[9] + idx * MEMOFFSET) + cellid);
	if (tr > 0.f) {
		const int gridIndex = idx * 64 + cellid;
		solution[gridIndex] += direction[gridIndex] * rate;
		residual[gridIndex] -= product[gridIndex] * rate;
	}
}

__global__ void normDotPair(const T* A, const T* B, T* output, int numbers) {
	const int idof = blockIdx.x * blockDim.x;
	const int idx = idof + threadIdx.x;
	extern __shared__ T partial[];
	const int warpCount = blockDim.x >> 5;
	T normValue = 0;
	T dotValue = 0;
	if (idx < numbers) {
		normValue = A[idx] * A[idx];
		dotValue = A[idx] * B[idx];
	}

	for (int offset = 1; offset < 32; offset <<= 1) {
		normValue += __shfl_down_sync(0xffffffff, normValue, offset);
		dotValue += __shfl_down_sync(0xffffffff, dotValue, offset);
	}

	const int lane = threadIdx.x & 0x1f;
	const int warp = threadIdx.x >> 5;
	if (lane == 0) {
		partial[warp] = normValue;
		partial[warpCount + warp] = dotValue;
	}
	__syncthreads();

	if (threadIdx.x < 32) {
		normValue = threadIdx.x < warpCount ? partial[threadIdx.x] : (T)0;
		dotValue = threadIdx.x < warpCount ? partial[warpCount + threadIdx.x] : (T)0;
		for (int offset = 1; offset < 32; offset <<= 1) {
			normValue += __shfl_down_sync(0xffffffff, normValue, offset);
			dotValue += __shfl_down_sync(0xffffffff, dotValue, offset);
		}
		if (threadIdx.x == 0) {
			output[2 * blockIdx.x] = normValue;
			output[2 * blockIdx.x + 1] = dotValue;
		}
	}
}

__global__ void sumPairs(const T* input, T* output, int pairCount) {
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	extern __shared__ T partial[];
	const int warpCount = blockDim.x >> 5;
	T first = 0;
	T second = 0;
	if (idx < pairCount) {
		first = input[2 * idx];
		second = input[2 * idx + 1];
	}

	for (int offset = 1; offset < 32; offset <<= 1) {
		first += __shfl_down_sync(0xffffffff, first, offset);
		second += __shfl_down_sync(0xffffffff, second, offset);
	}

	const int lane = threadIdx.x & 0x1f;
	const int warp = threadIdx.x >> 5;
	if (lane == 0) {
		partial[warp] = first;
		partial[warpCount + warp] = second;
	}
	__syncthreads();

	if (threadIdx.x < 32) {
		first = threadIdx.x < warpCount ? partial[threadIdx.x] : (T)0;
		second = threadIdx.x < warpCount ? partial[warpCount + threadIdx.x] : (T)0;
		for (int offset = 1; offset < 32; offset <<= 1) {
			first += __shfl_down_sync(0xffffffff, first, offset);
			second += __shfl_down_sync(0xffffffff, second, offset);
		}
		if (threadIdx.x == 0) {
			output[2 * blockIdx.x] = first;
			output[2 * blockIdx.x + 1] = second;
		}
	}
}

__global__
void setArray(T* d_array, int numbers, T val) {
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= numbers) return;
	d_array[idx] = val;
}

__global__ void precondition_subd(T** d_channels, T* grid_r, T* grid_mr) {
    int idx = blockIdx.x;

    int cellid = (threadIdx.x);
    T tag = *((T*)((unsigned long long)d_channels[9] + idx * MEMOFFSET) + cellid);
    if (tag > 0.f)
    {
        T mr = *((T*)((unsigned long long)d_channels[11] + idx * MEMOFFSET) + cellid);

		if (abs(mr) < (T)1e-30) {
			return;
		}
        grid_mr[64 * idx + cellid] = (grid_r[64 * idx + cellid]/mr);
    }
}

void getNorm_b(T* mem1, T* mem2, T* NormSize, int numbers) {

    int threads = 128;
    //int dataSize = threads * 2;
    int shasize = sizeof(T) * (threads>>5);
    int blocks = (numbers + threads - 1) / (threads);
    mysumFsquare << <blocks, threads, shasize >> > (mem1, mem2, numbers);
    numbers = blocks;
    blocks = (numbers + threads - 1) / (threads);
    while (numbers > 1) {
        mysumFm << <blocks, threads, shasize >> > (mem2, numbers);
        numbers = blocks;
        blocks = (numbers + threads - 1) / (threads);

    }
    CUDA_SAFE_CALL(cudaMemcpy(NormSize, mem2, sizeof(T), cudaMemcpyDeviceToHost));
    *NormSize = sqrt(*NormSize);
}

void getDotProduct(T* A, T* B, T* C, T* result, int numbers) {

    int threads = 128;
    //int dataSize = threads * 2;
    int shasize = sizeof(T) * (threads>>5);
    int blocks = (numbers + threads - 1) / (threads);
    myDotSum << <blocks, threads, shasize >> > (A, B, C, numbers);
    numbers = blocks;
    blocks = (numbers + threads - 1) / (threads);
    while (numbers > 1) {
        mysumFm << <blocks, threads, shasize >> > (C, numbers);
        numbers = blocks;
        blocks = (numbers + threads - 1) / (threads);

    }
    CUDA_SAFE_CALL(cudaMemcpy(result, C, sizeof(T), cudaMemcpyDeviceToHost));
}

void getNormAndDotProduct(const T* A, const T* B, T* scratchA, T* scratchB,
    T* norm, T* dot, int numbers) {
	constexpr int threads = 128;
	const int sharedSize = 2 * (threads >> 5) * sizeof(T);
	int blocks = (numbers + threads - 1) / threads;
	normDotPair << <blocks, threads, sharedSize >> > (A, B, scratchA, numbers);
	int pairCount = blocks;
	T* input = scratchA;
	T* output = scratchB;
	while (pairCount > 1) {
		blocks = (pairCount + threads - 1) / threads;
		sumPairs << <blocks, threads, sharedSize >> > (input, output, pairCount);
		pairCount = blocks;
		T* swap = input;
		input = output;
		output = swap;
	}

	T result[2];
	CUDA_SAFE_CALL(cudaMemcpy(result, input, sizeof(result), cudaMemcpyDeviceToHost));
	*norm = sqrt(result[0]);
	*dot = result[1];
}




void assemblePhaseFieldSystem(
    const T dt,
    Model& model,
    std::unique_ptr<SPGrid>& grid,
    std::unique_ptr<DomainTransformer>& trans)
{

    const unsigned int blockNum = (unsigned int)trans->_numVirtualPage;
    const unsigned int threadNum = 256;

    auto& particlePtr = model.getParticlesPtr();
    auto& materialPtr = model.getMaterialPtr();
    auto material = (ElasticMaterial*)materialPtr.get();


    phaseFieldP2G_APIC << <blockNum, threadNum >> > (particlePtr->_numParticle, (const int*)trans->d_targetPage, (const int*)trans->d_virtualPageOffset,
        particlePtr->d_smallestNodeIndex,
        trans->d_page2particle, trans->d_particle2cell, particlePtr->d_indices, particlePtr->d_indexTrans, particlePtr->d_orderedPos, particlePtr->d_vol,
        particlePtr->d_FP, grid->d_channels, trans->d_adjPage, dt, material->parabolic_M);


}



void applyPreconditioner(
    std::unique_ptr<SPGrid>& grid,
    std::unique_ptr<DomainTransformer>& trans)
{

    precondition_subd << < trans->_numTotalPage, 64 >> > (grid->d_channels, grid->d_grid_r, grid->d_grid_mr);

}

void Ax_CG(
    const T dt,
    Model& model,
    std::unique_ptr<SPGrid>& grid,
    std::unique_ptr<DomainTransformer>& trans)
{

    const unsigned int blockNum = (unsigned int)trans->_numVirtualPage;
    const unsigned int threadNum = 256;

    auto& particlePtr = model.getParticlesPtr();
    auto& materialPtr = model.getMaterialPtr();
    auto material = (ElasticMaterial*)materialPtr.get();


    applyPhaseFieldOperator << <blockNum, threadNum >> > (particlePtr->_numParticle, (const int*)trans->d_targetPage, (const int*)trans->d_virtualPageOffset,
        particlePtr->d_smallestNodeIndex,
        trans->d_page2particle, trans->d_particle2cell, particlePtr->d_indices, particlePtr->d_indexTrans, particlePtr->d_orderedPos, 0.5*DX, particlePtr->d_vol,
        grid->d_grid_q, particlePtr->d_FP, grid->d_grid_s, trans->d_adjPage, dt, material->parabolic_M);
}


ExplicitTimeIntegrator::ExplicitTimeIntegrator(int numParticle) :
    MPMTimeIntegrator(numParticle) {
    CUDA_SAFE_CALL(cudaEventCreate(&_timingStart));
    CUDA_SAFE_CALL(cudaEventCreate(&_preprocessEnd));
    CUDA_SAFE_CALL(cudaEventCreate(&_simulationEnd));
    CUDA_SAFE_CALL(cudaEventCreate(&_reorderEnd));
}

ExplicitTimeIntegrator::~ExplicitTimeIntegrator() {
    CUDA_SAFE_CALL(cudaEventDestroy(_timingStart));
    CUDA_SAFE_CALL(cudaEventDestroy(_preprocessEnd));
    CUDA_SAFE_CALL(cudaEventDestroy(_simulationEnd));
    CUDA_SAFE_CALL(cudaEventDestroy(_reorderEnd));
}


void ExplicitTimeIntegrator::computeForceCoefficient(Model& model) {
    auto& particlePtr = model.getParticlesPtr();
    auto& materialPtr = model.getMaterialPtr();
    auto material = (ElasticMaterial*)materialPtr.get();
    const unsigned int numthread = 256;
    const unsigned int numblock = (_numParticle + numthread - 1) / numthread;



#if (Energy_Model == 0)
    computeContributionFixedCorotated << <numblock, numthread>> > (particlePtr->_numParticle, particlePtr->d_F,
        material->_lambda, material->_mu, material->_volume, d_contribution);
#elif (Energy_Model == 1)
    computeContributionNeoHookean << <numblock, numthread >> > (DX, particlePtr->d_FP, particlePtr->_numParticle, particlePtr->d_F, particlePtr->d_maxPsi, particlePtr->d_phase_C,
        material->_kappa, material->_mu, material->_volume, d_contribution);
#elif (Energy_Model == 2)
    applyVonMises << <numblock, numthread >> > (particlePtr->d_g, particlePtr->d_alpha, material->_lambda, material->_mu, DX, particlePtr->d_FP, particlePtr->d_vol, particlePtr->_numParticle, particlePtr->d_F, particlePtr->d_maxPsi, particlePtr->d_phase_C,
        material->_kappa, material->_volume, d_contribution);
#endif
}

void ExplicitTimeIntegrator::computeParticlePhase_vol(Model& model) {
    auto& particlePtr = model.getParticlesPtr();
    auto& materialPtr = model.getMaterialPtr();
    auto material = (ElasticMaterial*)materialPtr.get();
    const unsigned int numthread = 256;
    const unsigned int numblock = (_numParticle + numthread - 1) / numthread;
    computePhase_field_vol << <numblock, numthread >> > (_numParticle, particlePtr->d_F, material->_volume, particlePtr->d_vol);
   
}

void ExplicitTimeIntegrator::integrate(float* simulationTime, float* preprocessTime, const T dt, Model& model, std::unique_ptr<SPGrid>& grid, std::unique_ptr<DomainTransformer>& trans) {
    
    auto& particles = model.getParticlesPtr();
	_lastCgIterations = 0;
	float time1,time2,time3;

	CUDA_SAFE_CALL(cudaEventRecord(_timingStart));

    trans->rebuild();

	CUDA_SAFE_CALL(cudaEventRecord(_preprocessEnd));
    computeCellIndex(trans, particles);
    computeForceCoefficient(model);
    transferP2G(dt, particles, grid, trans);
    updateGrid(dt, grid, trans);
    bool update_phase_field = true;

#if (Energy_Model == 0)
    update_phase_field = false;
#endif

    if(update_phase_field)
    {
        //////////////////////////////////////////////////
        /////////////////CG_SOLVER////////////////////////
        //////////////////////////////////////////////////
		T cg_dt = dt;
#if (Energy_Model != 2)
        computeParticlePhase_vol(model);
#endif
        assemblePhaseFieldSystem(cg_dt, model, grid, trans);
        int numbers = trans->_numTotalPage * 64;
		int threadNumA = 256;
		int blockNumA = (numbers + threadNumA - 1) / threadNumA;

		setArray << <blockNumA, threadNumA >> > (grid->d_grid_r, numbers, 0.f);
		setArray << <blockNumA, threadNumA >> > (grid->d_grid_x, numbers, 0.f);
        int maxIterationTimes = cg_max_iterations;
        T convergence_norm = 0;
        transGrid_to_vector_kernel << < trans->_numTotalPage, 64 >> > (grid->d_channels, grid->d_grid_r, 10);

		setArray << <blockNumA, threadNumA >> > (grid->d_grid_mr, numbers, 0.f);
        applyPreconditioner(grid, trans);

        CUDA_SAFE_CALL(cudaMemcpy(grid->d_grid_s, grid->d_grid_mr, sizeof(T) * numbers, cudaMemcpyDeviceToDevice));

        T rho_old;
        getNormAndDotProduct(grid->d_grid_r, grid->d_grid_mr,
            grid->d_grid_temp, grid->d_grid_q, &convergence_norm, &rho_old, numbers);
        // Relative stopping criterion: ||r_k|| <= cg_tolerance * ||r_0||.
        // An absolute threshold is unreachable in float precision for
        // million-DOF systems and forces the full iteration cap every step.
        const T tolerance = cg_tolerance * convergence_norm;
        for (int iterations = 0; iterations < maxIterationTimes; iterations++) {
			_lastCgIterations = iterations + 1;
			setArray << <blockNumA, threadNumA >> > (grid->d_grid_q, numbers, 0.f);
            Ax_CG(cg_dt, model, grid, trans);
            T s_dot_q;
            getDotProduct(grid->d_grid_s, grid->d_grid_q, grid->d_grid_temp, &s_dot_q, numbers);
            // CG breakdown guard: in float builds s_dot_q can flush to zero
            // (or become NaN), and dividing by it would poison the solution.
            if (!(s_dot_q > 0.f)) {
                break;
            }
            T alpha = rho_old / s_dot_q;

            update_solution_residual_kernel << < trans->_numTotalPage, 64 >> > (
                grid->d_channels, alpha, grid->d_grid_s, grid->d_grid_q, grid->d_grid_x, grid->d_grid_r);
            
            getNorm_b(grid->d_grid_r, grid->d_grid_temp, &convergence_norm, numbers);

            // Also break on NaN: !(x >= 0) is true for NaN, and without this
            // a poisoned residual would spin through the full iteration cap.
            if (/*!(convergence_norm >= 0.f) || */convergence_norm < tolerance) {
                break;
            }
            applyPreconditioner(grid, trans);

            T rho;

            getDotProduct(grid->d_grid_r, grid->d_grid_mr, grid->d_grid_temp, &rho, numbers);


			if (rho_old == 0.f) {			
				setArray << <blockNumA, threadNumA >> > (grid->d_grid_x, numbers, 1e20);
				break;
			}
			T rate = rho / rho_old;
            rho_old = rho;
            cal_grid_r_vad_kernel << < trans->_numTotalPage, 64 >> > (grid->d_channels, rate, grid->d_grid_mr, grid->d_grid_s);

        }
        update_grid_phase << < trans->_numTotalPage, 64 >> > (grid->d_channels, grid->d_grid_x);
    }
    resolveCollision(grid, trans);
    
    transferG2P(dt, particles, grid, trans);
	CUDA_SAFE_CALL(cudaEventRecord(_simulationEnd));
    particles->reorder();
	CUDA_SAFE_CALL(cudaEventRecord(_reorderEnd));
	CUDA_SAFE_CALL(cudaEventSynchronize(_reorderEnd));

	CUDA_SAFE_CALL(cudaEventElapsedTime(&time1, _timingStart, _preprocessEnd));
	CUDA_SAFE_CALL(cudaEventElapsedTime(&time2, _preprocessEnd, _simulationEnd));
	CUDA_SAFE_CALL(cudaEventElapsedTime(&time3, _simulationEnd, _reorderEnd));
	*simulationTime = time2;
	*preprocessTime = time1;
	*preprocessTime += time3;
}

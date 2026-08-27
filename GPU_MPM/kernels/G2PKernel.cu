#include "kernels/G2PKernel.cuh"

#include <cstdio>

__device__ void matrixMatrixMultiplication(const float* a, const float* b, float* c)
{
    c[0] = a[0] * b[0] + a[3] * b[1] + a[6] * b[2];
    c[1] = a[1] * b[0] + a[4] * b[1] + a[7] * b[2];
    c[2] = a[2] * b[0] + a[5] * b[1] + a[8] * b[2];
    c[3] = a[0] * b[3] + a[3] * b[4] + a[6] * b[5];
    c[4] = a[1] * b[3] + a[4] * b[4] + a[7] * b[5];
    c[5] = a[2] * b[3] + a[5] * b[4] + a[8] * b[5];
    c[6] = a[0] * b[6] + a[3] * b[7] + a[6] * b[8];
    c[7] = a[1] * b[6] + a[4] * b[7] + a[7] * b[8];
    c[8] = a[2] * b[6] + a[5] * b[7] + a[8] * b[8];
}

__device__ void matrixMatrixMultiplication(const double* a, const double* b, double* c)
{
    c[0] = a[0] * b[0] + a[3] * b[1] + a[6] * b[2];
    c[1] = a[1] * b[0] + a[4] * b[1] + a[7] * b[2];
    c[2] = a[2] * b[0] + a[5] * b[1] + a[8] * b[2];
    c[3] = a[0] * b[3] + a[3] * b[4] + a[6] * b[5];
    c[4] = a[1] * b[3] + a[4] * b[4] + a[7] * b[5];
    c[5] = a[2] * b[3] + a[5] * b[4] + a[8] * b[5];
    c[6] = a[0] * b[6] + a[3] * b[7] + a[6] * b[8];
    c[7] = a[1] * b[6] + a[4] * b[7] + a[7] * b[8];
    c[8] = a[2] * b[6] + a[5] * b[7] + a[8] * b[8];
}

__global__ void G2P_APIC(
    const int numParticle,
    const int* d_targetPages,
    const int* d_virtualPageOffsets,
    const int3* smallest_nodes,
    int* d_block_offsets,
    int* d_cellids,
    int* d_indices,
    int* d_indexTrans,
    vector3T* d_sorted_positions,
    T* d_sorted_C,
    T* d_sorted_C_sort,
    vector3T* d_sorted_velocities,
    T** d_channels,
    T* d_sorted_F,
    T* d_sorted_B,
    T* d_tmp,
    T dt, int** d_adjPage) {

    __shared__ T buffer[4][6][6][6];

    int pageid = d_targetPages[blockIdx.x] - 1; // from virtual to physical page
    int cellid = d_block_offsets[pageid]; // 
    int relParid = 256 * (blockIdx.x - d_virtualPageOffsets[pageid]) + threadIdx.x;
    int parid = cellid + relParid;


    if (threadIdx.x < 216) {

        int bidx = threadIdx.x / 36;
        int bidy = (threadIdx.x % 36) / 6;
        int bidz = threadIdx.x % 6;
        int ci = bidx % 4;
        int cj = bidy % 4;
        int ck = bidz % 4;

        int bi = bidx / 4;
        int bj = bidy / 4;
        int bk = bidz / 4;
        int block = (bi << 2) | (bj << 1) | bk;
        int page_idx = block ? d_adjPage[block - 1][pageid] : pageid;

        for (int v = 0; v < 3; ++v)
            buffer[v][bidx][bidy][bidz] =
            *((T*)((unsigned long long)d_channels[1 + v] + (int)page_idx * MEMOFFSET) + (ci * 16 + cj * 4 + ck));
        buffer[3][bidx][bidy][bidz] =
            *((T*)((unsigned long long)d_channels[7] + (int)page_idx * MEMOFFSET) + (ci * 16 + cj * 4 + ck));
    }
    __syncthreads();

    int smallest_node[3];
    if (relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid]) {
        cellid = d_cellids[parid] - 1;
        // quadratic B spline weights

        T wOneD[3][3], wgOneD[3][3];

        smallest_node[0] = smallest_nodes[cellid].x;
        smallest_node[1] = smallest_nodes[cellid].y;
        smallest_node[2] = smallest_nodes[cellid].z;

        T xp[3];
        xp[0] = d_sorted_positions[parid].x - smallest_node[0] * dx;
        xp[1] = d_sorted_positions[parid].y - smallest_node[1] * dx;
        xp[2] = d_sorted_positions[parid].z - smallest_node[2] * dx;

        for (int v = 0; v < 3; ++v) {
            T d0 = xp[v] * one_over_dx;
            T z = ((T)1.5 - d0);
            wOneD[v][0] = (T)0.5 * z * z;
            wgOneD[v][0] = -z;
            d0 = d0 - 1;
            wOneD[v][1] = (T)0.75 - d0 * d0;
            wgOneD[v][1] = -d0 * 2;
            z = (T)1.5 - (1 - d0);
            wOneD[v][2] = (T)0.5 * z * z;
            wgOneD[v][2] = z;
        }

        wgOneD[0][0] *= one_over_dx;
        wgOneD[0][1] *= one_over_dx;
        wgOneD[0][2] *= one_over_dx;
        wgOneD[1][0] *= one_over_dx;
        wgOneD[1][1] *= one_over_dx;
        wgOneD[1][2] *= one_over_dx;
        wgOneD[2][0] *= one_over_dx;
        wgOneD[2][1] *= one_over_dx;
        wgOneD[2][2] *= one_over_dx;

        for (int v = 0; v < 3; ++v) smallest_node[v] = smallest_node[v] & 0x3;

        T val[9]; for (int i = 0; i < 4; ++i) val[i] = 0.f;

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    // v_pic
                    T tmp = wOneD[0][i] * wOneD[1][j] * wOneD[2][k];

                    val[0] += tmp * buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];
                    val[1] += tmp * buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];
                    val[2] += tmp * buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];
                    val[3] += tmp * buffer[3][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];
                }
            }
        }

        __syncthreads();

        int parid_trans = d_indexTrans[parid];

        d_sorted_velocities[parid].x = val[0];
        d_sorted_velocities[parid].y = val[1];
        d_sorted_velocities[parid].z = val[2];

        T p_c = d_sorted_C[parid_trans];
        T new_c = p_c + val[3];

        d_sorted_C_sort[parid] = std::max(std::min(p_c, new_c), (T)0);

        d_sorted_positions[parid].x += val[0] * dt;
        d_sorted_positions[parid].y += val[1] * dt;
        d_sorted_positions[parid].z += val[2] * dt;

        for (int i = 0; i < 9; ++i) val[i] = 0.f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    // F
                    val[0] += buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wgOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    val[1] += buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wgOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    val[2] += buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wgOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    val[3] += buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wOneD[0][i] * wgOneD[1][j] * wOneD[2][k];
                    val[4] += buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wOneD[0][i] * wgOneD[1][j] * wOneD[2][k];
                    val[5] += buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wOneD[0][i] * wgOneD[1][j] * wOneD[2][k];
                    val[6] += buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wOneD[0][i] * wOneD[1][j] * wgOneD[2][k];
                    val[7] += buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wOneD[0][i] * wOneD[1][j] * wgOneD[2][k];
                    val[8] += buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * wOneD[0][i] * wOneD[1][j] * wgOneD[2][k];
                }
            }
        }

        __syncthreads();

        for (int i = 0; i < 9; ++i) val[i] = val[i] * dt;
        val[0] += 1.f;
        val[4] += 1.f;
        val[8] += 1.f;


        T F[9];


        for (int i = 0; i < 9; ++i) F[i] = d_sorted_F[parid_trans + i * numParticle];

        T result[9];
        matrixMatrixMultiplication(&(val[0]), F, result);

        for (int i = 0; i < 9; ++i) d_tmp[parid + (i)*numParticle] = result[i];
        for (int i = 0; i < 9; ++i) val[i] = 0.f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    // B
                    T tmp = wOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    val[0] += tmp * buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (i * dx - xp[0]);
                    val[1] += tmp * buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (i * dx - xp[0]);
                    val[2] += tmp * buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (i * dx - xp[0]);
                    val[3] += tmp * buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (j * dx - xp[1]);
                    val[4] += tmp * buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (j * dx - xp[1]);
                    val[5] += tmp * buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (j * dx - xp[1]);
                    val[6] += tmp * buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (k * dx - xp[2]);
                    val[7] += tmp * buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (k * dx - xp[2]);
                    val[8] += tmp * buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k] * (k * dx - xp[2]);

                }
            }
        }

        for (int i = 0; i < 9; ++i) d_tmp[parid + (i + 9) * numParticle] = val[i];
    }
}

__global__ void AxG2P_APIC(
    const int numParticle,
    const T L0,
    const int* d_targetPages,
    const int* d_virtualPageOffsets,
    const int3* smallest_nodes,
    int* d_block_offsets,
    int* d_cellids,
    int* d_indices,
    int* d_indexTrans,
    vector3T* d_sorted_positions,
    T* d_sorted_vol,
    vector3T* d_sorted_col,
    T* d_channels,
    int** d_adjPage) {
    __shared__ T buffer[6][6][6];

    int pageid = d_targetPages[blockIdx.x] - 1; // from virtual to physical page
    int cellid = d_block_offsets[pageid]; // 
    int relParid = 256 * (blockIdx.x - d_virtualPageOffsets[pageid]) + threadIdx.x;
    int parid = cellid + relParid;

    if (threadIdx.x < 216) {

        int bidx = threadIdx.x / 36;
        int bidy = (threadIdx.x % 36) / 6;
        int bidz = threadIdx.x % 6;

        int ci = bidx % 4;
        int cj = bidy % 4;
        int ck = bidz % 4;

        int bi = bidx / 4;
        int bj = bidy / 4;
        int bk = bidz / 4;
        int block = (bi << 2) | (bj << 1) | bk;
        int page_idx = block ? d_adjPage[block - 1][pageid] : pageid;


        buffer[bidx][bidy][bidz] =
            d_channels[page_idx * 64 + (ci * 16 + cj * 4 + ck)];
    }


    __syncthreads();

    int smallest_node[3];
    if (relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid]) {
        cellid = d_cellids[parid] - 1;
        // quadratic B spline weights

        T wOneD[3][3], wgOneD[3][3];

        smallest_node[0] = smallest_nodes[cellid].x;
        smallest_node[1] = smallest_nodes[cellid].y;
        smallest_node[2] = smallest_nodes[cellid].z;


        int parid_trans = d_indexTrans[parid];

        T xp[3];
        xp[0] = d_sorted_positions[parid].x - smallest_node[0] * dx;
        xp[1] = d_sorted_positions[parid].y - smallest_node[1] * dx;
        xp[2] = d_sorted_positions[parid].z - smallest_node[2] * dx;

        for (int v = 0; v < 3; ++v) {
            T d0 = xp[v] * one_over_dx;
            T z = ((T)1.5 - d0);
            wOneD[v][0] = (T)0.5 * z * z;
            wgOneD[v][0] = -z;
            d0 = d0 - 1;
            wOneD[v][1] = (T)0.75 - d0 * d0;
            wgOneD[v][1] = -d0 * 2;
            z = (T)1.5 - (1 - d0);
            wOneD[v][2] = (T)0.5 * z * z;
            wgOneD[v][2] = z;
        }

        wgOneD[0][0] *= one_over_dx;
        wgOneD[0][1] *= one_over_dx;
        wgOneD[0][2] *= one_over_dx;
        wgOneD[1][0] *= one_over_dx;
        wgOneD[1][1] *= one_over_dx;
        wgOneD[1][2] *= one_over_dx;
        wgOneD[2][0] *= one_over_dx;
        wgOneD[2][1] *= one_over_dx;
        wgOneD[2][2] *= one_over_dx;

        for (int v = 0; v < 3; ++v) smallest_node[v] = smallest_node[v] & 0x3;

        T val[3]; for (int i = 0; i < 3; i++) val[i] = 0;

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {

                    T wg[3];
                    wg[0] = wgOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    wg[1] = wOneD[0][i] * wgOneD[1][j] * wOneD[2][k];
                    wg[2] = wOneD[0][i] * wOneD[1][j] * wgOneD[2][k];

                    T g_c = buffer[smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];

                    val[0] += wg[0] * g_c;
                    val[1] += wg[1] * g_c;
                    val[2] += wg[2] * g_c;
                }
            }
        }

        __syncthreads();

        T PARA = d_sorted_vol[parid_trans] * 4.f * L0 * L0;
        d_sorted_col[parid_trans].x = val[0] * PARA;
        d_sorted_col[parid_trans].y = val[1] * PARA;
        d_sorted_col[parid_trans].z = val[2] * PARA;
    }
}
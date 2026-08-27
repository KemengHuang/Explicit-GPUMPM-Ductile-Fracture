#include "kernels/P2GKernel.cuh"

__device__ __forceinline__
void reduce_and_atomic_add(T& val,
    T* dst,
    int mark,
    int interval,
    bool bBoundary,
    unsigned int mask)
{
    // mask: lanes participating in this segmented reduction, explicitly
    // computed by the caller before any divergence (see P2G_APIC).
    T tmp;
    for (int iter = 1; iter <= mark; iter <<= 1) {
        tmp = __shfl_down_sync(mask, val, iter);
        if (interval >= iter) val += tmp;
    }
    if (bBoundary) atomicAdd(dst, val);
}

__global__ void P2G_APIC(
    const int numParticle,
    const int* d_targetPages,
    const int* d_virtualPageOffsets,
    const int3* smallest_nodes,
    const T* d_sigma,
    int* d_block_offsets,
    int* d_cellids,
    int* d_indices,
    int* d_indexTrans,
    vector3T* d_sorted_positions,
    T* d_sorted_C,
    T* d_sorted_masses,
    vector3T* d_sorted_velocities,
    T* d_B,
    T** d_channels,
    int** d_adjPage)
{
    __shared__ T buffer[10][6][6][6];
    int cellid = (10 * 6 * 6 * 6 + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < cellid; ++i)
        if (blockDim.x * i + threadIdx.x < 10 * 6 * 6 * 6)
            *((&buffer[0][0][0][0]) + blockDim.x * i + threadIdx.x) = (T)0;
    __syncthreads();

    int pageid = d_targetPages[blockIdx.x] - 1;
    cellid = d_block_offsets[pageid];
    int relParid = 256 * (blockIdx.x - d_virtualPageOffsets[pageid]) + threadIdx.x;
    int parid = cellid + relParid;

    int laneid = threadIdx.x & 0x1f;
    bool hasParticle = relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid];
    bool bBoundary;
    if (hasParticle)
    {
        cellid = d_cellids[parid] - 1;
        bBoundary = laneid == 0 || cellid + 1 != d_cellids[parid - 1];
    }
    else
        bBoundary = true;

    // Explicitly computed set of lanes that will execute the in-branch
    // segmented reductions below. Replaces __activemask(), which is only a
    // point-in-time query and is not a stable participation mask.
    unsigned int activeMask = __ballot_sync(0xffffffff, hasParticle);
    unsigned int mark = __ballot_sync(0xffffffff, bBoundary); // a bit-mask 
    mark = __brev(mark);
    unsigned int interval = min(__clz(mark << (laneid + 1)), 31 - laneid);
    mark = interval;
    for (int iter = 1; iter & 0x1f; iter <<= 1) {
        int tmp = __shfl_down_sync(0xffffffff, mark, iter);
        mark = tmp > mark ? tmp : mark; /*if (tmp > mark) mark = tmp;*/
    }
    mark = __shfl_sync(0xffffffff, mark, 0);
    __syncthreads();

    int smallest_node[3];

    if (relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid]) {
        T wOneD[3][3], wgOneD[3][3];

        smallest_node[0] = smallest_nodes[cellid].x;
        smallest_node[1] = smallest_nodes[cellid].y;
        smallest_node[2] = smallest_nodes[cellid].z;

        T sig[9];
        int parid_trans = d_indexTrans[parid];
        sig[0] = d_sigma[parid_trans + (0) * numParticle]; sig[1] = d_sigma[parid_trans + (1) * numParticle]; sig[2] = d_sigma[parid_trans + (2) * numParticle];
        sig[3] = d_sigma[parid_trans + (3) * numParticle]; sig[4] = d_sigma[parid_trans + (4) * numParticle]; sig[5] = d_sigma[parid_trans + (5) * numParticle];
        sig[6] = d_sigma[parid_trans + (6) * numParticle]; sig[7] = d_sigma[parid_trans + (7) * numParticle]; sig[8] = d_sigma[parid_trans + (8) * numParticle];

        T B[9];
        B[0] = d_B[parid_trans + 0 * numParticle]; B[1] = d_B[parid_trans + 1 * numParticle]; B[2] = d_B[parid_trans + 2 * numParticle];
        B[3] = d_B[parid_trans + 3 * numParticle]; B[4] = d_B[parid_trans + 4 * numParticle]; B[5] = d_B[parid_trans + 5 * numParticle];
        B[6] = d_B[parid_trans + 6 * numParticle]; B[7] = d_B[parid_trans + 7 * numParticle]; B[8] = d_B[parid_trans + 8 * numParticle];
        for (int i = 0; i < 9; ++i)
            B[i] *= D_inverse;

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

        T vel[3];
        vel[0] = d_sorted_velocities[parid_trans].x;
        vel[1] = d_sorted_velocities[parid_trans].y;
        vel[2] = d_sorted_velocities[parid_trans].z;

        smallest_node[0] = smallest_node[0] & 0x3;
        smallest_node[1] = smallest_node[1] & 0x3;
        smallest_node[2] = smallest_node[2] & 0x3;

        T mass = d_sorted_masses[d_indices[parid]];
        T C = d_sorted_C[parid_trans];

        T val;
        T wg[3];
        T xi_minus_xp[3];
        T weight;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {

                    weight = wOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    wg[0] = wgOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    wg[1] = wOneD[0][i] * wgOneD[1][j] * wOneD[2][k];
                    wg[2] = wOneD[0][i] * wOneD[1][j] * wgOneD[2][k];

                    xi_minus_xp[0] = i * dx - xp[0];
                    xi_minus_xp[1] = j * dx - xp[1];
                    xi_minus_xp[2] = k * dx - xp[2];

                    val = mass * weight;
                    reduce_and_atomic_add(val, &(buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = -(sig[0] * wg[0] + sig[3] * wg[1] + sig[6] * wg[2]);
                    reduce_and_atomic_add(val, &(buffer[4][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = -(sig[1] * wg[0] + sig[4] * wg[1] + sig[7] * wg[2]);
                    reduce_and_atomic_add(val, &(buffer[5][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = -(sig[2] * wg[0] + sig[5] * wg[1] + sig[8] * wg[2]);
                    reduce_and_atomic_add(val, &(buffer[6][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = weight * C;
                    reduce_and_atomic_add(val, &(buffer[7][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = weight;
                    reduce_and_atomic_add(val, &(buffer[8][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = 1.00f;
                    reduce_and_atomic_add(val, &(buffer[9][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = vel[0];
                    val += (B[0] * xi_minus_xp[0] + B[3] * xi_minus_xp[1] + B[6] * xi_minus_xp[2]);
                    val *= mass * weight;
                    reduce_and_atomic_add(val, &(buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = vel[1];
                    val += (B[1] * xi_minus_xp[0] + B[4] * xi_minus_xp[1] + B[7] * xi_minus_xp[2]);
                    val *= mass * weight;
                    reduce_and_atomic_add(val, &(buffer[2][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);

                    val = vel[2];
                    val += (B[2] * xi_minus_xp[0] + B[5] * xi_minus_xp[1] + B[8] * xi_minus_xp[2]);
                    val *= mass * weight;
                    reduce_and_atomic_add(val, &(buffer[3][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), mark, interval, bBoundary, activeMask);
                }
            }
        }
    }
    __syncthreads();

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

        for (int ii = 0; ii < 10; ++ii)
            if (buffer[ii][bidx][bidy][bidz] != 0)
                atomicAdd((T*)((unsigned long long)d_channels[ii] + page_idx * MEMOFFSET) + (ci * 16 + cj * 4 + ck), buffer[ii][bidx][bidy][bidz]);
    }
}

__global__ void volP2G_APIC(
    const int numParticle,
    const int* d_targetPages,
    const int* d_virtualPageOffsets,
    const int3* smallest_nodes,

    int* d_block_offsets,
    int* d_cellids,
    int* d_indices,
    int* d_indexTrans,
    vector3T* d_sorted_positions,
    T* d_sorted_vol,
    T** d_channels,
    int** d_adjPage,
    T dt,
    T parabolic_M)
{
    __shared__ T buffer[2][6][6][6];


    int pageid = d_targetPages[blockIdx.x] - 1;

    int cellid = (6 * 6 * 6 + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < cellid; ++i)
        if (blockDim.x * i + threadIdx.x < 6 * 6 * 6)
            *((&buffer[0][0][0][0]) + blockDim.x * i + threadIdx.x) = (T)0;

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

    if (threadIdx.x < 216) {
        int page_idx = block ? d_adjPage[block - 1][pageid] : pageid;
        buffer[1][bidx][bidy][bidz] =
            *((T*)((unsigned long long)d_channels[7] + (int)page_idx * MEMOFFSET) + (ci * 16 + cj * 4 + ck));
    }

    __syncthreads();


    cellid = d_block_offsets[pageid];
    int relParid = 256 * (blockIdx.x - d_virtualPageOffsets[pageid]) + threadIdx.x;
    int parid = cellid + relParid;

    int laneid = threadIdx.x & 0x1f;
    bool hasParticle = relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid];
    bool bBoundary;
    if (hasParticle)
    {
        cellid = d_cellids[parid] - 1;
        bBoundary = laneid == 0 || cellid + 1 != d_cellids[parid - 1];
    }
    else
        bBoundary = true;

    // Explicitly computed set of lanes that will execute the in-branch
    // segmented reductions below. Replaces __activemask(), which is only a
    // point-in-time query and is not a stable participation mask.
    unsigned int activeMask = __ballot_sync(0xffffffff, hasParticle);
    unsigned int mark = __ballot_sync(0xffffffff, bBoundary); // a bit-mask 
    mark = __brev(mark);
    unsigned int interval = min(__clz(mark << (laneid + 1)), 31 - laneid);
    mark = interval;
    for (int iter = 1; iter & 0x1f; iter <<= 1) {
        int tmp = __shfl_down_sync(0xffffffff, mark, iter);
        mark = tmp > mark ? tmp : mark; /*if (tmp > mark) mark = tmp;*/
    }
    mark = __shfl_sync(0xffffffff, mark, 0);
    __syncthreads();

    int smallest_node[3];

    if (relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid]) {
        T wOneD[3][3];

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
            d0 = d0 - 1;
            wOneD[v][1] = (T)0.75 - d0 * d0;
            z = (T)1.5 - (1 - d0);
            wOneD[v][2] = (T)0.5 * z * z;
        }

        smallest_node[0] = smallest_node[0] & 0x3;
        smallest_node[1] = smallest_node[1] & 0x3;
        smallest_node[2] = smallest_node[2] & 0x3;

        T p_vol = d_sorted_vol[parid_trans];
        T val;
        T g_c;
        T tmp;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {

                    g_c = buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];

                    val = p_vol * wOneD[0][i] * wOneD[1][j] * wOneD[2][k] * (g_c / dt + parabolic_M);
                    for (int iter = 1; iter <= mark; iter <<= 1) {
                        tmp = __shfl_down_sync(activeMask, val, iter);
                        if (interval >= iter) val += tmp;
                    }
                    if (bBoundary)
                        atomicAdd(&(buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), val);
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 216) {
        int page_idx = block ? d_adjPage[block - 1][pageid] : pageid;
        if (buffer[0][bidx][bidy][bidz] != 0)
            atomicAdd((T*)((unsigned long long)d_channels[10] + page_idx * MEMOFFSET) + (ci * 16 + cj * 4 + ck), buffer[0][bidx][bidy][bidz]);
    }
}

__global__ void preConditionP2G_APIC(
    const int numParticle,
    const int* d_targetPages,
    const int* d_virtualPageOffsets,
    const int3* smallest_nodes,

    int* d_block_offsets,
    int* d_cellids,
    int* d_indices,
    int* d_indexTrans,
    vector3T* d_sorted_positions,
    T* d_sorted_vol,
    T* d_sorted_FP,
    T** d_channels,
    int** d_adjPage,
    T dt,
    T parabolic_M)
{
    __shared__ T buffer[6][6][6];

    int cellid = (6 * 6 * 6 + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < cellid; ++i)
        if (blockDim.x * i + threadIdx.x < 6 * 6 * 6)
            *((&buffer[0][0][0]) + blockDim.x * i + threadIdx.x) = (T)0;

    __syncthreads();

    int pageid = d_targetPages[blockIdx.x] - 1;

    cellid = d_block_offsets[pageid];
    int relParid = 256 * (blockIdx.x - d_virtualPageOffsets[pageid]) + threadIdx.x;
    int parid = cellid + relParid;

    int laneid = threadIdx.x & 0x1f;
    bool hasParticle = relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid];
    bool bBoundary;
    if (hasParticle)
    {
        cellid = d_cellids[parid] - 1;
        bBoundary = laneid == 0 || cellid + 1 != d_cellids[parid - 1];
    }
    else
        bBoundary = true;

    // Explicitly computed set of lanes that will execute the in-branch
    // segmented reductions below. Replaces __activemask(), which is only a
    // point-in-time query and is not a stable participation mask.
    unsigned int activeMask = __ballot_sync(0xffffffff, hasParticle);
    unsigned int mark = __ballot_sync(0xffffffff, bBoundary); // a bit-mask 
    mark = __brev(mark);
    unsigned int interval = min(__clz(mark << (laneid + 1)), 31 - laneid);
    mark = interval;
    for (int iter = 1; iter & 0x1f; iter <<= 1) {
        int tmp = __shfl_down_sync(0xffffffff, mark, iter);
        mark = tmp > mark ? tmp : mark; /*if (tmp > mark) mark = tmp;*/
    }
    mark = __shfl_sync(0xffffffff, mark, 0);
    __syncthreads();

    int smallest_node[3];

    if (relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid]) {
        T wOneD[3][3];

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
            d0 = d0 - 1;
            wOneD[v][1] = (T)0.75 - d0 * d0;
            z = (T)1.5 - (1 - d0);
            wOneD[v][2] = (T)0.5 * z * z;
        }

        smallest_node[0] = smallest_node[0] & 0x3;
        smallest_node[1] = smallest_node[1] & 0x3;
        smallest_node[2] = smallest_node[2] & 0x3;

        T vol = d_sorted_vol[parid_trans];
        T FP = d_sorted_FP[parid_trans];
        T val;
        T tmp;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    val = vol * wOneD[0][i] * wOneD[1][j] * wOneD[2][k] * (FP * parabolic_M + (1.f / dt));
                    for (int iter = 1; iter <= mark; iter <<= 1) {
                        tmp = __shfl_down_sync(activeMask, val, iter);
                        if (interval >= iter) val += tmp;
                    }
                    if (bBoundary)
                        atomicAdd(&(buffer[smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), val);
                }
            }
        }
    }
    __syncthreads();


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


        if (buffer[bidx][bidy][bidz] != 0)
            atomicAdd((T*)((unsigned long long)d_channels[11] + page_idx * MEMOFFSET) + (ci * 16 + cj * 4 + ck), buffer[bidx][bidy][bidz]);
    }
}




__global__ void AxP2G_APIC(
    const int numParticle,
    const int* d_targetPages,
    const int* d_virtualPageOffsets,
    const int3* smallest_nodes,
    int* d_block_offsets,
    int* d_cellids,
    int* d_indices,
    int* d_indexTrans,
    vector3T* d_sorted_positions,
    vector3T* d_sorted_col,
    T* d_sorted_vol,
    T* d_ax,
    T* d_FP,
    T* d_channels,
    int** d_adjPage,
    T dt,
    T parabolic_M)
{
    __shared__ T buffer[2][6][6][6];
    int cellid = (6 * 6 * 6 + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < cellid; ++i)
        if (blockDim.x * i + threadIdx.x < 6 * 6 * 6)
            *((&buffer[0][0][0][0]) + blockDim.x * i + threadIdx.x) = (T)0;

    int pageid = d_targetPages[blockIdx.x] - 1;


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

    if (threadIdx.x < 216) {
        int page_idx = block ? d_adjPage[block - 1][pageid] : pageid;
        buffer[1][bidx][bidy][bidz] =
            d_channels[page_idx * 64 + (ci * 16 + cj * 4 + ck)];
    }
    __syncthreads();


    cellid = d_block_offsets[pageid];
    int relParid = 256 * (blockIdx.x - d_virtualPageOffsets[pageid]) + threadIdx.x;
    int parid = cellid + relParid;

    int laneid = threadIdx.x & 0x1f;
    bool hasParticle = relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid];
    bool bBoundary;
    if (hasParticle)
    {
        cellid = d_cellids[parid] - 1;
        bBoundary = laneid == 0 || cellid + 1 != d_cellids[parid - 1];
    }
    else
        bBoundary = true;

    // Explicitly computed set of lanes that will execute the in-branch
    // segmented reductions below. Replaces __activemask(), which is only a
    // point-in-time query and is not a stable participation mask.
    unsigned int activeMask = __ballot_sync(0xffffffff, hasParticle);
    unsigned int mark = __ballot_sync(0xffffffff, bBoundary); // a bit-mask 
    mark = __brev(mark);
    unsigned int interval = min(__clz(mark << (laneid + 1)), 31 - laneid);
    mark = interval;
    for (int iter = 1; iter & 0x1f; iter <<= 1) {
        int tmp = __shfl_down_sync(0xffffffff, mark, iter);
        mark = tmp > mark ? tmp : mark; /*if (tmp > mark) mark = tmp;*/
    }
    mark = __shfl_sync(0xffffffff, mark, 0);
    __syncthreads();

    int smallest_node[3];

    if (relParid < d_block_offsets[pageid + 1] - d_block_offsets[pageid]) {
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



        smallest_node[0] = smallest_node[0] & 0x3;
        smallest_node[1] = smallest_node[1] & 0x3;
        smallest_node[2] = smallest_node[2] & 0x3;

        T p_vol = d_sorted_vol[parid_trans];
        T p_fp = d_FP[parid_trans];
        vector3T col = d_sorted_col[parid_trans];

        T val;
        T wg[3];
        T HW;
        T g_x;
        T tmp;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {


                    wg[0] = wgOneD[0][i] * wOneD[1][j] * wOneD[2][k];
                    wg[1] = wOneD[0][i] * wgOneD[1][j] * wOneD[2][k];
                    wg[2] = wOneD[0][i] * wOneD[1][j] * wgOneD[2][k];

                    HW = wg[0] * col.x + wg[1] * col.y + wg[2] * col.z;

                    g_x = buffer[1][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k];

                    val = g_x * p_vol * wOneD[0][i] * wOneD[1][j] * wOneD[2][k] * (p_fp * parabolic_M + 1.f / dt) + HW * parabolic_M;
                    for (int iter = 1; iter <= mark; iter <<= 1) {
                        tmp = __shfl_down_sync(activeMask, val, iter);
                        if (interval >= iter)  val += tmp;
                    }

                    if (bBoundary)
                        atomicAdd(&(buffer[0][smallest_node[0] + i][smallest_node[1] + j][smallest_node[2] + k]), val);

                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 216) {

        int page_idx = block ? d_adjPage[block - 1][pageid] : pageid;
        if (buffer[0][bidx][bidy][bidz] != 0)
            atomicAdd(&d_ax[page_idx * 64 + (ci * 16 + cj * 4 + ck)], buffer[0][bidx][bidy][bidz]);
    }
}


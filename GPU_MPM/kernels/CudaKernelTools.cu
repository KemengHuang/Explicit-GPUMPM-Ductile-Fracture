//
// CudaKernelTools.cu
// GPUMPM_HKM
//
// created by Kemeng Huang on 2020/05/23
// Copyright (c) 2020 Kemeng Huang. All rights reserved.
//

#include "kernels/CudaKernelTools.cuh"
#include "kernels/cuda_tools.h"

namespace {

constexpr int threads_size = 256;  // threads per block; each block scans 2 * threads_size elements

// Device buffer holding the per-block sums of every recursion level.
int* recursive_sum = nullptr;

// Hillis-Steele style in-block scan over 2 * blockDim.x elements.
// Shared memory is zero-padded past cellNum so that a tail block (and its
// block sum) stays correct instead of reading uninitialized shared memory.
__global__
void In_Prefix_Sum_Kernel(const int* cell_offset, int* out_offset, int* block_sum, int cellNum)
{
	const int ds = blockDim.x << 1;
	const int idof = __mul24(ds, blockIdx.x);
	const int x_idp = threadIdx.x + idof;
	extern __shared__ int data[];
	data[threadIdx.x] = (x_idp < cellNum) ? cell_offset[x_idp] : 0;
	const int nextDb = x_idp + blockDim.x;
	data[threadIdx.x + blockDim.x] = (nextDb < cellNum) ? cell_offset[nextDb] : 0;
	__syncthreads();
	int iSize = 1;
	int b = 0;
	int gpSize, gpId, x_id, P;
	while (iSize < ds)
	{
		gpSize = iSize;
		iSize <<= 1;
		gpId = (threadIdx.x >> b) + 1;
		x_id = (gpId << b) + threadIdx.x;
		b++;
		P = ((gpId - 1) << b) + (gpSize - 1);
		data[x_id] += data[P];
		__syncthreads();
	}
	if (x_idp < cellNum) out_offset[x_idp] = data[threadIdx.x];
	if (nextDb < cellNum) out_offset[nextDb] = data[threadIdx.x + blockDim.x];
	if (threadIdx.x == blockDim.x - 1) {
		block_sum[blockIdx.x] = data[ds - 1];
	}
}

__global__
void Ex_Prefix_Sum_Kernel(const int* cell_offset, int* out_offset, int* block_sum, int cellNum)
{
	const int ds = blockDim.x << 1;
	const int idof = __mul24(ds, blockIdx.x);
	const int x_idp = threadIdx.x + idof;
	extern __shared__ int data[];
	data[threadIdx.x] = (x_idp < cellNum) ? cell_offset[x_idp] : 0;
	const int nextDb = x_idp + blockDim.x;
	data[threadIdx.x + blockDim.x] = (nextDb < cellNum) ? cell_offset[nextDb] : 0;
	__syncthreads();
	int iSize = 1;
	int b = 0;
	int gpSize, gpId, x_id, P;
	while (iSize < ds)
	{
		gpSize = iSize;
		iSize <<= 1;
		gpId = (threadIdx.x >> b) + 1;
		x_id = (gpId << b) + threadIdx.x;
		b++;
		P = ((gpId - 1) << b) + (gpSize - 1);
		data[x_id] += data[P];
		__syncthreads();
	}
	if (x_idp < cellNum) out_offset[x_idp + 1] = data[threadIdx.x];
	if (nextDb < cellNum) out_offset[nextDb + 1] = data[threadIdx.x + blockDim.x];
	if (threadIdx.x == blockDim.x - 1) {
		block_sum[blockIdx.x] = data[ds - 1];
	}
}

__global__
void In_Prefix_Sum_Kernel_Recursive(int* cell_offset, int* block_sum, int offset, int recursive_off, int cellNum)
{
	const int ds = blockDim.x << 1;
	const int idof = __mul24(ds, blockIdx.x);
	const int x_idp = threadIdx.x + idof;
	extern __shared__ int data[];
	data[threadIdx.x] = (x_idp < cellNum) ? cell_offset[x_idp + offset] : 0;
	const int nextDb = x_idp + blockDim.x;
	data[threadIdx.x + blockDim.x] = (nextDb < cellNum) ? cell_offset[nextDb + offset] : 0;
	__syncthreads();
	int iSize = 1;
	int b = 0;
	int gpSize, gpId, x_id, P;
	while (iSize < ds)
	{
		gpSize = iSize;
		iSize <<= 1;
		gpId = (threadIdx.x >> b) + 1;
		x_id = (gpId << b) + threadIdx.x;
		b++;
		P = ((gpId - 1) << b) + (gpSize - 1);
		data[x_id] += data[P];
		__syncthreads();
	}
	if (x_idp < cellNum) cell_offset[x_idp + offset] = data[threadIdx.x];
	if (nextDb < cellNum) cell_offset[nextDb + offset] = data[threadIdx.x + blockDim.x];
	if (threadIdx.x == blockDim.x - 1) {
		block_sum[blockIdx.x + recursive_off] = data[ds - 1];
	}
}

__global__
void addOffset(int* cell_offset, const int* block_sum, int recursive_off, int cellNum)
{
	const int x_idp = __mul24(blockDim.x, (blockIdx.x + 1)) + threadIdx.x;
	if (x_idp >= cellNum) return;
	cell_offset[x_idp] += block_sum[recursive_off + blockIdx.x];
}

} // anonymous namespace

void Allocate_Prefix_Sum_RecursiveMem_Int(int num) {
	int dataSize = threads_size << 1;
	int blockNum_temp = (num + (dataSize - 1)) / (dataSize);
	int recursive_size = 1;
	while (blockNum_temp > 1) {
		recursive_size += blockNum_temp;
		blockNum_temp = (blockNum_temp + dataSize - 1) / dataSize;
	}
	CUDA_SAFE_CALL(cudaMalloc((void**)&recursive_sum, recursive_size * sizeof(int)));
}

void Free_Prefix_Sum_RecursiveMem_Int() {
	CUDA_SAFE_CALL(cudaFree(recursive_sum));
}

void In_Prefix_Sum_Recursive_Int(int offsetI, int blockNum, int* inputArray, int Number, int offset)
{
	int dataSize = threads_size << 1;
	unsigned int memSize = sizeof(int) * dataSize;
	In_Prefix_Sum_Kernel_Recursive << <blockNum, threads_size, memSize >> > (inputArray, recursive_sum, offsetI, offset, Number);
	if (blockNum == 1) {
		return;
	}
	int newBlockNum = (blockNum + (dataSize - 1)) / dataSize;
	int newOffset = offset + blockNum;
	In_Prefix_Sum_Recursive_Int(offset, newBlockNum, recursive_sum, blockNum, newOffset);
	addOffset << <blockNum - 1, dataSize >> > (inputArray, recursive_sum, offset, Number);
}

void Ex_Prefix_Sum_Int(int* inputArray, int* outputArray, int Number)
{
	int dataSize = threads_size << 1;
	int blockNum = (Number + (dataSize - 1)) / dataSize;
	unsigned int memSize = sizeof(int) * dataSize;
	Ex_Prefix_Sum_Kernel << <blockNum, threads_size, memSize >> > (inputArray, outputArray, recursive_sum, Number);
	if (blockNum == 1) {
		return;
	}
	int newBlockNum = (blockNum + (dataSize - 1)) / dataSize;
	In_Prefix_Sum_Recursive_Int(0, newBlockNum, recursive_sum, blockNum, blockNum);
	addOffset << <blockNum - 1, dataSize >> > (outputArray + 1, recursive_sum, 0, Number);
}

void In_Prefix_Sum_Int(int* inputArray, int* outputArray, int Number)
{
	int dataSize = threads_size << 1;
	int blockNum = (Number + (dataSize - 1)) / dataSize;
	unsigned int memSize = sizeof(int) * dataSize;
	In_Prefix_Sum_Kernel << <blockNum, threads_size, memSize >> > (inputArray, outputArray, recursive_sum, Number);
	if (blockNum == 1) {
		return;
	}
	int newBlockNum = (blockNum + (dataSize - 1)) / dataSize;
	In_Prefix_Sum_Recursive_Int(0, newBlockNum, recursive_sum, blockNum, blockNum);
	addOffset << <blockNum - 1, dataSize >> > (outputArray, recursive_sum, 0, Number);
}

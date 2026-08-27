//
// CudaKernelTools.cuh
// GPUMPM_HKM
//
// created by Kemeng Huang on 2020/05/23
// Copyright (c) 2020 Kemeng Huang. All rights reserved.
//

#pragma once

// Block-scan based prefix sums over int arrays of arbitrary length.
// Each block scans 2 * 256 elements; per-block sums are scanned recursively.
// Allocate_Prefix_Sum_RecursiveMem_Int must be called once before the first use
// (with an upper bound of the array length) and Free_... once at teardown.

void Allocate_Prefix_Sum_RecursiveMem_Int(int num);

void Free_Prefix_Sum_RecursiveMem_Int();

void In_Prefix_Sum_Recursive_Int(int offsetI, int blockNum, int* inputArray, int Number, int offset);

// Exclusive prefix sum. outputArray must have room for Number + 1 elements;
// outputArray[0] is not written by the kernel and must be zeroed by the caller.
void Ex_Prefix_Sum_Int(int* inputArray, int* outputArray, int Number);

void In_Prefix_Sum_Int(int* inputArray, int* outputArray, int Number);

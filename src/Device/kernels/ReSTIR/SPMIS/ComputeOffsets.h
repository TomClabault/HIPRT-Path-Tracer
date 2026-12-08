/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_SPMIS_COMPUTE_OFFSETS_H
#define KERNELS_RESTIR_SPMIS_COMPUTE_OFFSETS_H

#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/RenderData.h"

#ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
ReSTIR_PT_SPMIS_ComputeOffsets(unsigned short int* cell_counters,
							   unsigned short int* cell_non_zero_reservoir_counters,
							   unsigned int* global_cell_offset_counter,
							   unsigned int* cell_offsets,
							   unsigned int size)
#else
GLOBAL_KERNEL_SIGNATURE(void)
inline ReSTIR_PT_SPMIS_ComputeOffsets(AtomicType<unsigned short int>* cell_counters,
									  AtomicType<unsigned short int>* cell_non_zero_reservoir_counters,
									  AtomicType<unsigned int>* global_cell_offset_counter,
									  unsigned int* cell_offsets,
									  unsigned int size,
									  unsigned int x)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
#endif

	if (x >= size)
		return;

	unsigned int hash_cell_index = x;

	// ReSTIR_PT_SPMIS_CountCells() counts the pixels with a zero reservoir of the cell in 'cell_counters' and its pixels with a non-zero reservoir in
	// 'cell_non_zero_reservoir_counters': 'cell_counters' holds every pixel of the cell after this kernel
	unsigned short int zero_reservoir_count		= hippt::atomic_load(&cell_counters[hash_cell_index]);
	unsigned short int non_zero_reservoir_count = hippt::atomic_load(&cell_non_zero_reservoir_counters[hash_cell_index]);
	unsigned short int cell_count				= static_cast<unsigned short int>(zero_reservoir_count + non_zero_reservoir_count);
	cell_counters[hash_cell_index]				= cell_count;

	unsigned int cell_offset = hippt::atomic_fetch_add(global_cell_offset_counter, (unsigned int)cell_count);

	cell_offsets[hash_cell_index] = cell_offset;
}

#endif // #ifndef KERNELS_RESTIR_SPMIS_COMPUTE_OFFSETS_H

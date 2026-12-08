/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_SPMIS_COUNT_CELLS_H
#define KERNELS_RESTIR_SPMIS_COUNT_CELLS_H

#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Counts the pixels of every cell and numbers each pixel in its cell. One thread per pixel.
 *
 * The pixels with a non-zero reservoir (important pixels) are sorted first in their cell: 'cell_non_zero_reservoir_counters' counts them and
 * 'all_pixel_index_in_cell' holds their index in the cell. The pixels with a zero reservoir come after the important pixels of their cell, whose
 * count is only known once every pixel is counted: they are numbered among themselves, with RESTIR_PT_SPMIS_ZERO_RESERVOIR_INDEX_IN_CELL_FLAG set
 * in their index, and ReSTIR_PT_SPMIS_Sort() adds the count of the important pixels of the cell to that index.
 *
 * 'cell_counters' counts the pixels with a zero reservoir only: ReSTIR_PT_SPMIS_ComputeOffsets() adds the important pixels of the cell to it
 */
#ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
ReSTIR_PT_SPMIS_CountCells(unsigned int* all_pixel_hashes,
						   unsigned int* all_pixel_index_in_cell,
						   unsigned short int* cell_counters,
						   unsigned short int* cell_non_zero_reservoir_counters,
						   unsigned int* cell_confidence_sums,
						   ReSTIRPTReservoir* reservoirs,
						   unsigned int size)
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline ReSTIR_PT_SPMIS_CountCells(unsigned int* all_pixel_hashes,
								  unsigned int* all_pixel_index_in_cell,
								  AtomicType<unsigned short int>* cell_counters,
								  AtomicType<unsigned short int>* cell_non_zero_reservoir_counters,
								  AtomicType<unsigned int>* cell_confidence_sums,
								  ReSTIRPTReservoir* reservoirs,
								  unsigned int size,
								  int linear_pixel_index)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	const uint32_t linear_pixel_index = blockIdx.x * blockDim.x + threadIdx.x;
#endif

	if (linear_pixel_index >= size)
		return;

	unsigned int cell_index = all_pixel_hashes[linear_pixel_index];
	if (cell_index == HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX)
		return;

	hippt::atomic_fetch_add(&cell_confidence_sums[cell_index], (unsigned int)reservoirs[linear_pixel_index].confidence);

	unsigned int index_in_cell;
	bool important = reservoirs[linear_pixel_index].UCW > 0.0f;
	if (important)
		index_in_cell = hippt::atomic_fetch_add(&cell_non_zero_reservoir_counters[cell_index], (unsigned short int)1);
	else
		index_in_cell = RESTIR_PT_SPMIS_ZERO_RESERVOIR_INDEX_IN_CELL_FLAG | hippt::atomic_fetch_add(&cell_counters[cell_index], (unsigned short int)1);

	all_pixel_index_in_cell[linear_pixel_index] = index_in_cell;
}

#endif // #ifndef KERNELS_RESTIR_SPMIS_COUNT_CELLS_H

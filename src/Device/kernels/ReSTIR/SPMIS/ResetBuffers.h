/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_SPMIS_RESET_BUFFERS_H
#define KERNELS_RESTIR_SPMIS_RESET_BUFFERS_H

#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/RenderData.h"

#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_SPMIS_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void)
ReSTIR_PT_SPMIS_ResetBuffers()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline ReSTIR_PT_SPMIS_ResetBuffers(HIPRTRenderData render_data, int index)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_SPMIS_RENDER_DATA);

	const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
#endif

	if (index >= render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y)
		return;

	ReSTIRPTSPMISSettings& spmis_settings = render_data.render_settings.restir_pt_settings.spmis_settings;

	spmis_settings.all_pixel_hashes[index]				   = HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;
	spmis_settings.all_pixel_hashes_checksums[index]	   = HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;
	spmis_settings.all_pixels_index_in_cell[index]		   = 0;
	spmis_settings.pixel_indices_sorted[index]			   = HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;
	spmis_settings.cell_pixels_counters[index]			   = 0;
	spmis_settings.cell_non_zero_reservoir_counters[index] = 0;
	spmis_settings.cell_offsets[index]					   = 0;
	spmis_settings.cell_confidence_sums[index]			   = 0;
	*spmis_settings.cell_total_count_counter			   = 0;
	spmis_settings.cell_occupied[index]					   = 0;
	spmis_settings.cell_alive_list[index]				   = HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;

	// Every counter of the cell build is emptied here: the first cell build after this reset does not launch ReSTIR_PT_SPMIS_ResetCellsData
	if (index == 0)
		*spmis_settings.cell_global_offset_counter = 0;
}

#endif // #ifndef KERNELS_RESTIR_SPMIS_RESET_BUFFERS_H

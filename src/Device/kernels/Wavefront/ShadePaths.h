/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_WAVEFRONT_SHADE_PATHS_H
#define KERNELS_WAVEFRONT_SHADE_PATHS_H

#include "Device/includes/Wavefront/WavefrontMaterialFamilyChunks.h"
#include "Device/includes/Wavefront/WavefrontShading.h"

/**
 * Shades the vertex of the path 'path_index' of the queue of the material family 'materialFamily'
 */
template <unsigned int materialFamily>
struct WavefrontShadeFamilyPath
{
	HIPRT_DEVICE HIPRT_FORCEINLINE static void process(HIPRTRenderData& render_data, unsigned int path_index, unsigned int bounce_count)
	{
		if (render_data.wavefront_data.path_state_flags[path_index] & WAVEFRONT_PATH_STATE_TERMINAL)
			return;

		wavefront_shade_path<false, WavefrontFamilyMaterial<materialFamily>>(render_data, bounce_count, path_index);
	}
};

#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char WAVEFRONT_SHADE_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void)
__launch_bounds__(64) WavefrontShadePaths(unsigned int bounce_count)
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline WavefrontShadePaths(HIPRTRenderData render_data, unsigned int bounce_count, unsigned int queue_slot)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(WAVEFRONT_SHADE_RENDER_DATA);

	// TracePaths or the secondary classification pass has appended the paths to the queue of the material family of their hit.
	//
	// One chunk of the material family queues per block, every material family in this launch (WavefrontMaterialFamilyChunks.h)
	wavefront_process_material_family_chunk<WavefrontShadeFamilyPath>(render_data, blockIdx.x, threadIdx.x, bounce_count);
#else  // #ifdef __KERNELCC__
	unsigned int queue_stride = render_data.wavefront_data.path_capacity;

	// TracePaths or the secondary classification pass has appended the paths to the queue of the material family of their hit
	unsigned int material_family   = KERNEL_MATERIAL_SPECIALIZATION;
	unsigned int family_queue_base = material_family * render_data.wavefront_data.path_capacity;

	unsigned int queue_count = render_data.wavefront_data.material_family_counts[material_family];
	if (queue_count > render_data.wavefront_data.path_capacity)
		queue_count = render_data.wavefront_data.path_capacity;

	for (; queue_slot < queue_count; queue_slot += queue_stride)
	{
		unsigned int path_index = render_data.wavefront_data.material_family_indices[family_queue_base + queue_slot];
		if (path_index >= render_data.wavefront_data.path_capacity)
			continue;

		if (render_data.wavefront_data.path_state_flags[path_index] & WAVEFRONT_PATH_STATE_TERMINAL)
			continue;

		wavefront_shade_path<false>(render_data, bounce_count, path_index);
	}
#endif // #ifdef __KERNELCC__
}

#endif // #ifndef KERNELS_WAVEFRONT_SHADE_PATHS_H

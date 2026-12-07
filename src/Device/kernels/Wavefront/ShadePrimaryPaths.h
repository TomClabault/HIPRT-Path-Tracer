/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_WAVEFRONT_SHADE_PRIMARY_PATHS_H
#define KERNELS_WAVEFRONT_SHADE_PRIMARY_PATHS_H

#include "Device/includes/Wavefront/WavefrontMaterialFamilyChunks.h"
#include "Device/includes/Wavefront/WavefrontShading.h"

/**
 * Shades the primary hit of the pixel 'pixel_index' of the queue of the material family 'materialFamily'
 */
template <unsigned int materialFamily>
struct WavefrontShadePrimaryFamilyPath
{
	HIPRT_DEVICE HIPRT_FORCEINLINE static void process(HIPRTRenderData& render_data, unsigned int pixel_index, unsigned int bounce_count)
	{
		wavefront_shade_path<true, WavefrontFamilyMaterial<materialFamily>>(render_data, bounce_count, pixel_index);
	}
};

// The CPU renderer does not run the wavefront path tracer: the kernel only exists on the GPU
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char WAVEFRONT_SHADE_PRIMARY_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) WavefrontShadePrimaryPaths(unsigned int bounce_count)
{
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(WAVEFRONT_SHADE_PRIMARY_RENDER_DATA);

	// The camera rays pass has appended the active pixels to the queue of the material family of their primary hit.
	//
	// One chunk of the material family queues per block, every material family in this launch (WavefrontMaterialFamilyChunks.h)
	wavefront_process_material_family_chunk<WavefrontShadePrimaryFamilyPath>(render_data, blockIdx.x, threadIdx.x, bounce_count);
}
#endif // #ifdef __KERNELCC__

#endif // #ifndef KERNELS_WAVEFRONT_SHADE_PRIMARY_PATHS_H

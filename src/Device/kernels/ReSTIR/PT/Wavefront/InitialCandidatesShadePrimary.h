/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_PT_WAVEFRONT_INITIAL_CANDIDATES_SHADE_PRIMARY_H
#define KERNELS_RESTIR_PT_WAVEFRONT_INITIAL_CANDIDATES_SHADE_PRIMARY_H

#include "Device/includes/ReSTIR/PT/Wavefront/WavefrontInitialCandidates.h"
#include "Device/includes/Wavefront/WavefrontMaterialFamilyChunks.h"

/**
 * Shades the primary hit of the pixel 'pixel_index' of the queue of the material family 'materialFamily': every primary hit of the queue starts
 * the path tree 'path_tree_index' of its pixel
 */
template <unsigned int materialFamily>
struct ReSTIRPTWavefrontShadePrimaryFamilyPath
{
	HIPRT_DEVICE HIPRT_FORCEINLINE static void process(HIPRTRenderData& render_data,
													   unsigned int pixel_index,
													   unsigned int bounce_count,
													   unsigned int path_tree_index)
	{
		ReSTIR_PT_wavefront_shade_path<true, ReSTIRPTWavefrontFamilyMaterial<materialFamily>>(render_data, bounce_count, path_tree_index, pixel_index);
	}
};

#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_WAVEFRONT_SHADE_PRIMARY_RENDER_DATA[sizeof(HIPRTRenderData)];
}

GLOBAL_KERNEL_SIGNATURE(void)
// Blocks of at most 64 threads let the kernel use 216 VGPRs (7 waves per SIMD) instead of the 192 of a 1024-thread block: the shading of the primary
// hits of all the material families spills fewer registers with them
__launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(7)))
ReSTIR_PT_WavefrontInitialCandidatesShadePrimary(unsigned int bounce_count, unsigned int path_tree_index)

#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline ReSTIR_PT_WavefrontInitialCandidatesShadePrimary(
	HIPRTRenderData render_data, unsigned int bounce_count, unsigned int path_tree_index, unsigned int material_family, unsigned int queue_slot)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_WAVEFRONT_SHADE_PRIMARY_RENDER_DATA);

	// The camera rays pass has appended the active pixels to the queue of the material family of their primary hit. The path trees after the
	// first one read a copy of these queues that the render pass restores before each of them.
	//
	// One chunk of the material family queues per block, every material family in this launch (WavefrontMaterialFamilyChunks.h)
	wavefront_process_material_family_chunk<ReSTIRPTWavefrontShadePrimaryFamilyPath>(render_data, blockIdx.x, threadIdx.x, bounce_count, path_tree_index);
#else  // #ifdef __KERNELCC__
	// The CPU shades the queue of every material family, given by 'material_family', with the material of the KernelMaterialSpecializationAll
	// family
	unsigned int queue_stride = render_data.wavefront_data.path_capacity;

	// The camera rays pass has appended the active pixels to the queue of the material family of their primary hit. The path trees after the
	// first one read a copy of these queues that the render pass restores before each of them
	unsigned int family_queue_base = material_family * render_data.wavefront_data.path_capacity;

	unsigned int queue_count = render_data.wavefront_data.material_family_counts[material_family];
	if (queue_count > render_data.wavefront_data.path_capacity)
		queue_count = render_data.wavefront_data.path_capacity;

	for (; queue_slot < queue_count; queue_slot += queue_stride)
	{
		unsigned int pixel_index = render_data.wavefront_data.material_family_indices[family_queue_base + queue_slot];
		if (pixel_index >= render_data.wavefront_data.path_capacity)
			continue;

		ReSTIR_PT_wavefront_shade_path<true, ReSTIRPTWavefrontFamilyMaterial<KernelMaterialSpecializationAll>>(render_data, bounce_count, path_tree_index,
																											   pixel_index);
	}
#endif // #ifdef __KERNELCC__
}

#endif // #ifndef KERNELS_RESTIR_PT_WAVEFRONT_INITIAL_CANDIDATES_SHADE_PRIMARY_H

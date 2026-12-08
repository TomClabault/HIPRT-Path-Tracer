/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_PT_WAVEFRONT_INITIAL_CANDIDATES_SHADE_H
#define KERNELS_RESTIR_PT_WAVEFRONT_INITIAL_CANDIDATES_SHADE_H

#ifdef __KERNELCC__
// The deferred light PDFs are inlined into this kernel (InitialCandidatesUtils.h): its register count stays the same with them, and the kernel is
// faster without their two calls, which receive the deferred MIS context and the hit of the path by reference
#define RESTIR_PT_DEFERRED_LIGHT_PDF_INLINING HIPRT_FORCEINLINE
#endif

#include "Device/includes/ReSTIR/PT/Wavefront/WavefrontInitialCandidates.h"
#include "Device/includes/Wavefront/WavefrontMaterialFamilyChunks.h"

/**
 * Shades the vertex of the path 'path_index' of the queue of the material family 'materialFamily' in the path tree 'path_tree_index'
 */
template <unsigned int materialFamily>
struct ReSTIRPTWavefrontShadeFamilyPath
{
	HIPRT_DEVICE HIPRT_FORCEINLINE static void process(HIPRTRenderData& render_data,
													   unsigned int path_index,
													   unsigned int bounce_count,
													   unsigned int path_tree_index)
	{
		// The secondary vertices are only shaded for the paths that have not ended
		if (render_data.wavefront_data.path_state_flags[path_index] & WAVEFRONT_PATH_STATE_TERMINAL)
			return;

		ReSTIR_PT_wavefront_shade_path<false, ReSTIRPTWavefrontFamilyMaterial<materialFamily>>(render_data, bounce_count, path_tree_index, path_index);
	}
};

#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_WAVEFRONT_SHADE_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) ReSTIR_PT_WavefrontInitialCandidatesShade(unsigned int bounce_count, unsigned int path_tree_index)
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline ReSTIR_PT_WavefrontInitialCandidatesShade(
	HIPRTRenderData render_data, unsigned int bounce_count, unsigned int path_tree_index, unsigned int material_family, unsigned int queue_slot)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_WAVEFRONT_SHADE_RENDER_DATA);

	// The trace kernel has appended the paths to the queue of the material family of their hit.
	//
	// One chunk of the material family queues per block, every material family in this launch (WavefrontMaterialFamilyChunks.h)
	wavefront_process_material_family_chunk<ReSTIRPTWavefrontShadeFamilyPath>(render_data, blockIdx.x, threadIdx.x, bounce_count, path_tree_index);
#else  // #ifdef __KERNELCC__
	// The CPU shades the queue of every material family, given by 'material_family', with the material of the KernelMaterialSpecializationAll
	// family
	unsigned int queue_stride = render_data.wavefront_data.path_capacity;

	// The trace kernel has appended the paths to the queue of the material family of their hit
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

		ReSTIR_PT_wavefront_shade_path<false, ReSTIRPTWavefrontFamilyMaterial<KernelMaterialSpecializationAll>>(render_data, bounce_count, path_tree_index,
																												path_index);
	}
#endif // #ifdef __KERNELCC__
}

#endif // #ifndef KERNELS_RESTIR_PT_WAVEFRONT_INITIAL_CANDIDATES_SHADE_H

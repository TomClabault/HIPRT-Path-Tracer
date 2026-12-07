/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_INCLUDES_RESTIR_PT_WAVEFRONT_WAVEFRONT_SHADE_MATERIAL_FAMILIES_H
#define DEVICE_INCLUDES_RESTIR_PT_WAVEFRONT_WAVEFRONT_SHADE_MATERIAL_FAMILIES_H

#include "Device/includes/ReSTIR/PT/Wavefront/WavefrontInitialCandidates.h"

/**
 * The shading kernels of the ReSTIR PT initial candidates shade every material family in one launch. The queues of the material families are cut
 * into chunks of KernelWorkgroupThreadCount slots, the chunks of one family after those of the previous one, and every block shades one chunk:
 * every wave shades the vertices of a single material family, with the material type of that family.
 *
 * One kernel per material family, each on its own stream, would need a join of the family streams before the trace kernel: the HIP runtime on
 * Windows resolves cross-stream waits on the CPU and the GPU idles at every join. Blocks that loop over several chunks would keep the chunk bounds
 * of every family live across all the inlined shading functions and spill many more registers.
 *
 * The host launches one block per chunk that the queues can need: one per KernelWorkgroupThreadCount paths, plus one partial chunk per material
 * family after the first. The blocks past the last chunk have no work
 */

// Number of material families that the trace kernel sorts the vertices into: only the principled BSDF has families other than
// KernelMaterialSpecializationAll (WavefrontRoutingConfiguration)
#if BSDFKernelModel == BSDF_PRINCIPLED
#define RESTIR_PT_WAVEFRONT_MATERIAL_FAMILY_COUNT KernelMaterialSpecializationCount
#else
#define RESTIR_PT_WAVEFRONT_MATERIAL_FAMILY_COUNT 1
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

/**
 * Number of vertices in the queue of the material family 'material_family'
 */
HIPRT_DEVICE unsigned int ReSTIR_PT_wavefront_material_family_queue_count(const HIPRTRenderData& render_data, unsigned int material_family)
{
	unsigned int queue_count = render_data.wavefront_data.material_family_counts[material_family];
	if (queue_count > render_data.wavefront_data.path_capacity)
		queue_count = render_data.wavefront_data.path_capacity;

	return queue_count;
}

/**
 * Shades the vertex of the slot 'queue_slot' of the queue of the material family 'materialFamily', which holds 'queue_count' vertices
 */
template <bool initialize_primary_path, unsigned int materialFamily>
HIPRT_DEVICE HIPRT_FORCEINLINE void ReSTIR_PT_wavefront_shade_material_family_slot(
	HIPRTRenderData& render_data, unsigned int bounce_count, unsigned int path_tree_index, unsigned int queue_slot, unsigned int queue_count)
{
	if (queue_slot >= queue_count)
		return;

	// The camera rays pass (primary hits) or the trace kernel has appended the paths to the queue of the material family of their vertex
	unsigned int family_queue_base = materialFamily * render_data.wavefront_data.path_capacity;

	unsigned int path_index = render_data.wavefront_data.material_family_indices[family_queue_base + queue_slot];
	if (path_index >= render_data.wavefront_data.path_capacity)
		return;

	// Every primary hit of the queue starts a path, the secondary vertices are only shaded for the paths that have not ended
	if constexpr (!initialize_primary_path)
	{
		if (render_data.wavefront_data.path_state_flags[path_index] & WAVEFRONT_PATH_STATE_TERMINAL)
			return;
	}

	ReSTIR_PT_wavefront_shade_path<initialize_primary_path, ReSTIRPTWavefrontFamilyMaterial<materialFamily>>(render_data, bounce_count, path_tree_index,
																											 path_index);
}

/**
 * Shades the slot 'thread_index' of the chunk 'chunk_index' of the material family queues, counted from the first chunk of the material family
 * 'materialFamily'.
 *
 * Forced inline: the inliner keeps the instances of the later material families out of line, and each call then costs a call frame and the
 * spills of the caller's live registers around the shading of a whole vertex
 */
template <bool initialize_primary_path, unsigned int materialFamily = 0>
HIPRT_DEVICE HIPRT_FORCEINLINE void ReSTIR_PT_wavefront_shade_material_families(
	HIPRTRenderData& render_data, unsigned int bounce_count, unsigned int path_tree_index, unsigned int chunk_index, unsigned int thread_index)
{
	unsigned int queue_count = ReSTIR_PT_wavefront_material_family_queue_count(render_data, materialFamily);

	unsigned int chunk_count = (queue_count + KernelWorkgroupThreadCount - 1) / KernelWorkgroupThreadCount;
	if (chunk_index < chunk_count)
	{
		unsigned int queue_slot = chunk_index * KernelWorkgroupThreadCount + thread_index;

		ReSTIR_PT_wavefront_shade_material_family_slot<initialize_primary_path, materialFamily>(render_data, bounce_count, path_tree_index, queue_slot,
																								queue_count);

		return;
	}

	if constexpr (materialFamily + 1 < RESTIR_PT_WAVEFRONT_MATERIAL_FAMILY_COUNT)
	{
		ReSTIR_PT_wavefront_shade_material_families<initialize_primary_path, materialFamily + 1>(render_data, bounce_count, path_tree_index,
																								 chunk_index - chunk_count, thread_index);
	}
}

#endif // #ifndef DEVICE_INCLUDES_RESTIR_PT_WAVEFRONT_WAVEFRONT_SHADE_MATERIAL_FAMILIES_H

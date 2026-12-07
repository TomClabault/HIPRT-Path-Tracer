/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_INCLUDES_WAVEFRONT_WAVEFRONT_MATERIAL_FAMILY_CHUNKS_H
#define DEVICE_INCLUDES_WAVEFRONT_WAVEFRONT_MATERIAL_FAMILY_CHUNKS_H

#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * The wavefront kernels that process the paths of the material family queues handle every material family in one launch. The queues of the
 * material families are cut into chunks of KernelWorkgroupThreadCount slots, the chunks of one family after those of the previous one, and every
 * block processes one chunk: every wave processes the paths of a single material family, with the material type of that family.
 *
 * One kernel per material family, each on its own stream, would need a join of the family streams before the next kernel: the HIP runtime on
 * Windows resolves cross-stream waits on the CPU and the GPU idles at every join. Blocks that loop over several chunks would keep the chunk bounds
 * of every family live across all the inlined processing functions and spill many more registers.
 *
 * The host launches one block per chunk that the queues can need: one per KernelWorkgroupThreadCount paths, plus one partial chunk per material
 * family after the first. The blocks past the last chunk have no work
 */

// Number of material families that the vertices are sorted into: only the principled BSDF has families other than
// KernelMaterialSpecializationAll (WavefrontRoutingConfiguration)
#if BSDFKernelModel == BSDF_PRINCIPLED
#define WAVEFRONT_MATERIAL_FAMILY_COUNT KernelMaterialSpecializationCount
#else
#define WAVEFRONT_MATERIAL_FAMILY_COUNT 1
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

/**
 * Number of paths in the queue of the material family 'material_family'
 */
HIPRT_DEVICE unsigned int wavefront_material_family_queue_count(const HIPRTRenderData& render_data, unsigned int material_family)
{
	unsigned int queue_count = render_data.wavefront_data.material_family_counts[material_family];
	if (queue_count > render_data.wavefront_data.path_capacity)
		queue_count = render_data.wavefront_data.path_capacity;

	return queue_count;
}

/**
 * Processes the path of the slot 'thread_index' of the chunk 'chunk_index' of the material family queues, counted from the first chunk of the
 * material family 'materialFamily', with 'FamilyPathProcessor<family>::process(render_data, path_index, arguments...)', 'family' being the
 * material family of the chunk.
 *
 * Forced inline: the inliner keeps the instances of the later material families out of line, and each call then costs a call frame and the
 * spills of the caller's live registers around the processing of a whole path
 */
template <template <unsigned int> class FamilyPathProcessor, unsigned int materialFamily = 0, typename... Arguments>
HIPRT_DEVICE HIPRT_FORCEINLINE void wavefront_process_material_family_chunk(HIPRTRenderData& render_data,
																			unsigned int chunk_index,
																			unsigned int thread_index,
																			Arguments... arguments)
{
	unsigned int queue_count = wavefront_material_family_queue_count(render_data, materialFamily);

	unsigned int chunk_count = (queue_count + KernelWorkgroupThreadCount - 1) / KernelWorkgroupThreadCount;
	if (chunk_index < chunk_count)
	{
		unsigned int queue_slot = chunk_index * KernelWorkgroupThreadCount + thread_index;
		if (queue_slot >= queue_count)
			return;

		unsigned int family_queue_base = materialFamily * render_data.wavefront_data.path_capacity;

		unsigned int path_index = render_data.wavefront_data.material_family_indices[family_queue_base + queue_slot];
		if (path_index >= render_data.wavefront_data.path_capacity)
			return;

		FamilyPathProcessor<materialFamily>::process(render_data, path_index, arguments...);

		return;
	}

	if constexpr (materialFamily + 1 < WAVEFRONT_MATERIAL_FAMILY_COUNT)
	{
		wavefront_process_material_family_chunk<FamilyPathProcessor, materialFamily + 1>(render_data, chunk_index - chunk_count, thread_index, arguments...);
	}
}

#endif // #ifndef DEVICE_INCLUDES_WAVEFRONT_WAVEFRONT_MATERIAL_FAMILY_CHUNKS_H

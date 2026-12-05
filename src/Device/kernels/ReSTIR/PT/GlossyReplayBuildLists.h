/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_BUILD_LISTS_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_BUILD_LISTS_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/ReSTIR/PT/GlossyReplay.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Tile lists of the reuse domains of the glossy replay shift (GlossyReplay.h), after the split kernel: every glossy pixel appends itself to the list of
 * the glossy pixels of its tile, every pixel with a shiftable glossy sample to the list of the donors of its tile (the counts are zeroed by the host
 * before). The order of a list does not matter: the draws are uniform over it. In the frame that measures the automatic switch of the shift, it also counts
 * the pixels with a primary hit and the donors
 *
 * One thread per pixel over 8 x 8 blocks. Traces no ray
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_GlossyReplayBuildLists()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_GlossyReplayBuildLists(HIPRTRenderData render_data, int x, int y)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_RENDER_DATA);
#endif

#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

#ifdef __KERNELCC__
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
#endif
	if (x >= render_data.render_settings.render_resolution.x || y >= render_data.render_settings.render_resolution.y)
		return;

	unsigned int pixel_index = x + y * render_data.render_settings.render_resolution.x;

	const ReSTIRPTGlossyReplaySettings& glossy_replay = render_data.render_settings.restir_pt_settings.glossy_replay;

	if (!render_data.aux_buffers.pixel_active[pixel_index] || render_data.g_buffer.first_hit_prim_index[pixel_index] == -1)
		return;

	// Measurement of the automatic switch: pixels with a primary hit
	if (glossy_replay.frame_counters != nullptr)
		hippt::atomic_fetch_add(&glossy_replay.frame_counters[1], 1u);

	if (!ReSTIR_PT_glossy_replay_glossy_pixel(render_data, pixel_index))
		return;

	unsigned int tile_index = ReSTIR_PT_glossy_replay_tile_index(render_data, static_cast<int>(x), static_cast<int>(y));

	unsigned int glossy_slot = hippt::atomic_fetch_add(&glossy_replay.tile_glossy_counts[tile_index], 1u);
	glossy_replay.tile_glossy_lists[tile_index * RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS + glossy_slot] = pixel_index;

	if ((glossy_replay.inputs[pixel_index].flags & RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE) == 0)
		return;

	unsigned int donor_slot = hippt::atomic_fetch_add(&glossy_replay.tile_donor_counts[tile_index], 1u);
	glossy_replay.tile_donor_lists[tile_index * RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS + donor_slot] = pixel_index;

	// Measurement of the automatic switch: pixels with a shiftable glossy sample
	if (glossy_replay.frame_counters != nullptr)
		hippt::atomic_fetch_add(&glossy_replay.frame_counters[0], 1u);

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_BUILD_LISTS_H

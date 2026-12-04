/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_EVALUATE_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_EVALUATE_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/ReSTIR/PT/GlossyReplay.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Exact evaluations of the glossy replay shift (GlossyReplay.h): every queued work item (a sample at a pixel) is evaluated with the replay of its BSDF
 * sample at x1, the traced ray to x2' and the visibility of x2' -> x3. Writes the luminance and the geometry factor of the item, and the integrand of the
 * center items of the slots.
 *
 * One thread per pixel (the BVH traversal stack has one slot per pixel), each thread processes the queue with a stride of the pixel count. Two rays per
 * item, nothing else live across them
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_GlossyReplayEvaluate()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_GlossyReplayEvaluate(HIPRTRenderData render_data, int x)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_RENDER_DATA);
#endif

#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

#ifdef __KERNELCC__
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
#endif
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);
	if (x >= pixel_count)
		return;

	const ReSTIRPTGlossyReplaySettings& glossy_replay = render_data.render_settings.restir_pt_settings.glossy_replay;

	unsigned int queue_size = *glossy_replay.queue_size;

	for (unsigned int queue_index = x; queue_index < queue_size; queue_index += pixel_count)
	{
		unsigned int entry			  = glossy_replay.queue[queue_index];
		unsigned int receiver_index	  = entry / RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS;
		unsigned int item			  = entry % RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS;
		unsigned int item_entry_index = item * pixel_count + receiver_index;

		unsigned int evaluating_pixel_index = static_cast<unsigned int>(glossy_replay.item_pixels[item_entry_index]);
		unsigned int owner_pixel_index		= static_cast<unsigned int>(glossy_replay.item_owners[item_entry_index]);

		float geometry;
		ColorRGB32F value = ReSTIR_PT_glossy_replay_evaluate(render_data, glossy_replay.inputs[owner_pixel_index], evaluating_pixel_index, geometry);

		glossy_replay.item_targets[item_entry_index]	= value.luminance();
		glossy_replay.item_geometries[item_entry_index] = geometry;
		if (item < RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS)
			glossy_replay.slot_values[item_entry_index] = value;
	}

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_EVALUATE_H

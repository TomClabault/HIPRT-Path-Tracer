/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_DELTA_REPLAY_SPLIT_INPUTS_H
#define DEVICE_RESTIR_PT_DELTA_REPLAY_SPLIT_INPUTS_H

#ifdef __KERNELCC__
// The target function is inlined into this kernel (TargetFunction.h): the kernel evaluates it once per pixel, and the sample and the surface of the
// pixel do not go through scratch memory to reach it
#define RESTIR_PT_TARGET_FUNCTION_INLINING HIPRT_FORCEINLINE
#endif

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Hash.h"
#include "Device/includes/ReSTIR/PT/DeltaReplay.h"
#include "Device/includes/ReSTIR/PT/TargetFunction.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Splits the initial candidates reservoirs by lobe class (DeltaReplay.h), after the mirror G-buffers and before the spatial reuse:
 *	- continuous class: the sample stays in the initial candidates buffer, the input of the reuse of the continuous class
 *	- level k: the sample goes to the input of level k, with the UCW of the virtual pixel (the stored UCW times the delta values of the engine) and the
 *	  full target function at the own mirror point. The initial candidates buffer then holds an empty reservoir at the pixel
 *	- exact class: no input holds it, its value is added exactly by the shading
 * Every input holds an empty reservoir (confidence 1) at the pixels whose sample is of another class.
 *
 * One thread per pixel over 8 x 8 blocks. Traces no ray
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_DeltaReplaySplitInputs()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_DeltaReplaySplitInputs(HIPRTRenderData render_data, int x, int y)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_RENDER_DATA);
#endif

#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE

#ifdef __KERNELCC__
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
#endif
	if (x >= render_data.render_settings.render_resolution.x || y >= render_data.render_settings.render_resolution.y)
		return;

	unsigned int pixel_index = x + y * render_data.render_settings.render_resolution.x;

	const ReSTIRPTDeltaReplaySettings& delta_replay = render_data.render_settings.restir_pt_settings.delta_replay;
	ReSTIRPTReservoir* continuous_input_reservoirs	= render_data.render_settings.restir_pt_settings.initial_candidates.initial_candidates_buffer;

	// The input of a level is only read at the pixels with a mirror point of that level
	int levels = ReSTIR_PT_delta_replay_levels(render_data);
	for (int level = 1; level <= levels; level++)
		if (delta_replay.g_buffers[level].first_hit_prim_index[pixel_index] != -1)
			delta_replay.level_input_reservoirs[level - 1][pixel_index] = ReSTIR_PT_delta_replay_empty_reservoir();

	if (!render_data.aux_buffers.pixel_active[pixel_index] || render_data.g_buffer.first_hit_prim_index[pixel_index] == -1)
		return;

	ReSTIRPTReservoir reservoir = continuous_input_reservoirs[pixel_index];
	if (!(reservoir.UCW > 0.0f))
		// No sample: the empty reservoir stays in every input
		return;

	unsigned int sample_class = delta_replay.sample_classes[pixel_index];
	if (sample_class == RESTIR_PT_DELTA_REPLAY_CLASS_CONTINUOUS)
		return;

	// Every other class leaves the input of the reuse of the continuous class
	continuous_input_reservoirs[pixel_index] = ReSTIR_PT_delta_replay_empty_reservoir();

	// The exact value of the class is added by the mirror G-buffer passes
	if (sample_class == RESTIR_PT_DELTA_REPLAY_CLASS_EXACT)
		return;

	// The own path took the delta bounces but the pixel has no mirror point there (grazing normal-mapped cases): the sample has no virtual pixel
	int level = static_cast<int>(sample_class);
	if (level > levels || delta_replay.g_buffers[level].first_hit_prim_index[pixel_index] == -1)
		return;

	Xorshift32Generator random_number_generator(wang_hash(render_data.get_updated_random_seed(pixel_index) ^ 0x2545F491u));

	ReSTIRPTSurface mirror_surface = ReSTIR_PT_delta_replay_get_surface(render_data, delta_replay.g_buffers[level], pixel_index, random_number_generator);

	ReSTIRPTReservoir level_reservoir = reservoir;

	// The stored UCW is the one of the target function with the engine's delta value DELTA_DISTRIBUTION_HIGH_VALUE x F of every delta bounce, the UCW
	// of the virtual pixel is the one of the target function with F only (the delta factors of the mirror G-buffers)
	for (int delta_bounce = 0; delta_bounce < level; delta_bounce++)
		level_reservoir.UCW *= MaterialConstants::DELTA_DISTRIBUTION_HIGH_VALUE;

	// The target function of the sample at its virtual pixel without the delta factors: the full target function at the own mirror point, the same
	// function the center pixel of the reuse evaluates for the samples of its neighbors
	level_reservoir.sample.target_function = ReSTIR_PT_evaluate_target_function<false>(render_data, reservoir.sample, mirror_surface, random_number_generator);

	delta_replay.level_input_reservoirs[level - 1][pixel_index] = level_reservoir;
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_DELTA_REPLAY_SPLIT_INPUTS_H

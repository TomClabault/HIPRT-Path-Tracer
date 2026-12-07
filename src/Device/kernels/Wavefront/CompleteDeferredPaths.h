/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_WAVEFRONT_COMPLETE_DEFERRED_PATHS_H
#define KERNELS_WAVEFRONT_COMPLETE_DEFERRED_PATHS_H

#include "Device/includes/Wavefront/WavefrontCommon.h"
#include "Device/includes/Wavefront/WavefrontMaterialFamilyChunks.h"

// The deferred completion is routed by material family with the principled BSDF and the NEE estimator whose deferred MIS evaluates the stored
// light candidates with the material of the previous vertex (get_wavefront_routing_configuration())
#if BSDFKernelModel == BSDF_PRINCIPLED && DirectLightNEEEstimator == LSS_RIS_BSDF_AND_LIGHT
#define WAVEFRONT_DEFERRED_COMPLETION_ROUTED_BY_MATERIAL_FAMILY KERNEL_OPTION_TRUE
#else
#define WAVEFRONT_DEFERRED_COMPLETION_ROUTED_BY_MATERIAL_FAMILY KERNEL_OPTION_FALSE
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED && DirectLightNEEEstimator == LSS_RIS_BSDF_AND_LIGHT

// Non-family completion uses the completion queue; family-routed completion scans the preceding shade queues and filters terminal paths and misses.
template <typename PreviousBSDFMaterialType>
HIPRT_DEVICE static void wavefront_complete_terminated_path(HIPRTRenderData& render_data, unsigned int path_index)
{
	RayPayloadCommon ray_payload(NoInitTag{});
	hiprtRay ray;
	HitInfo closest_hit_info;
	bool intersection_found;
	wavefront_load_secondary_material_state(render_data, path_index, ray_payload, closest_hit_info, intersection_found);

	bool terminal_path = (render_data.wavefront_data.path_state_flags[path_index] & WAVEFRONT_PATH_STATE_TERMINAL) != 0;
	if (!terminal_path && intersection_found)
		return;

	wavefront_load_secondary_shading_state(render_data, path_index, ray_payload, ray, closest_hit_info);

	Xorshift32Generator random_number_generator(render_data.wavefront_data.path_rng_states[path_index]);
	WavefrontShadowSink shadow_sink(render_data, path_index, ray_payload.throughput, ray_payload.bounce, WAVEFRONT_SHADOW_PHASE_DEFERRED_COMPLETION);
	NEEDeferredMISContext nee_deferred_MIS_context;
	wavefront_load_nee_deferred_mis_context(render_data, path_index, nee_deferred_MIS_context);

	EffectiveMaterialEmission current_hit_emission;
	current_hit_emission.emission		= ColorRGB32F(0.0f);
	current_hit_emission.emission_flags = 0u;

	if (intersection_found)
	{
		int material_index = render_data.buffers.material_indices[closest_hit_info.primitive_index];
		load_effective_emission(render_data, material_index, closest_hit_info.texcoords, current_hit_emission);
	}

#if DirectLightNEEEstimator == LSS_RIS_BSDF_AND_LIGHT
	ResolvedMaterialUserControlsCache previous_resolved_user_controls;
	previous_resolved_user_controls.validity_mask = 0;

	// Stored light candidates are evaluated at the previous vertex even when the continuation ray misses or hits nonemissive geometry.
	if (nee_deferred_MIS_context.last_primary_gbuffer_path_index == NEE_DEFERRED_INVALID_PATH_INDEX)
		previous_resolved_user_controls = wavefront_load_resolved_material_user_controls(render_data, path_index, previous_resolved_user_controls);

#if WavefrontDeferNEEShadowTraversal == KERNEL_OPTION_TRUE
	ray_payload.ray_color += do_deferred_NEE_MIS<PreviousBSDFMaterialType, NEE_SHADOW_WAVEFRONT>(
		render_data, intersection_found, ray_payload, closest_hit_info, current_hit_emission, nee_deferred_MIS_context, previous_resolved_user_controls,
		random_number_generator, &shadow_sink);
#else
	ray_payload.ray_color += do_deferred_NEE_MIS<PreviousBSDFMaterialType>(render_data, intersection_found, ray_payload, closest_hit_info, current_hit_emission,
																		   nee_deferred_MIS_context, previous_resolved_user_controls, random_number_generator);
#endif
#else
	ray_payload.ray_color += do_deferred_NEE_MIS(render_data, intersection_found, ray_payload, closest_hit_info, current_hit_emission, nee_deferred_MIS_context,
												 random_number_generator);
#endif

	shadow_sink.finish_emission();

	int x = static_cast<int>(path_index % render_data.render_settings.render_resolution.x);
	int y = static_cast<int>(path_index / render_data.render_settings.render_resolution.x);

	if (terminal_path)
	{
		if (shadow_sink.has_work())
			shadow_sink.mark_pending_finalize(ray_payload, random_number_generator);
		else
			wavefront_finalize_path(render_data, path_index, x, y, ray_payload, random_number_generator);
		return;
	}

	ray_payload.ray_color += path_tracing_miss_gather_envmap(render_data, ray_payload, ray.direction, path_index);
	ray_payload.next_ray_state = RayState::MISSED;

	if (shadow_sink.has_work())
		shadow_sink.mark_pending_finalize(ray_payload, random_number_generator);
	else
		wavefront_finalize_path(render_data, path_index, x, y, ray_payload, random_number_generator);
}

/**
 * Completes the path 'path_index' of the queue of the material family 'materialFamily' if it has ended or missed
 */
template <unsigned int materialFamily>
struct WavefrontCompleteFamilyPath
{
	HIPRT_DEVICE HIPRT_FORCEINLINE static void process(HIPRTRenderData& render_data, unsigned int path_index)
	{
		// The family queues hold the paths shaded at this bounce, including the ones that TracePaths has continued
		unsigned int path_flags = render_data.wavefront_data.path_state_flags[path_index];
		if (!(path_flags & WAVEFRONT_PATH_STATE_TERMINAL) && (path_flags & WAVEFRONT_PATH_STATE_INTERSECTION_FOUND))
			return;

		wavefront_complete_terminated_path<WavefrontFamilyMaterial<materialFamily>>(render_data, path_index);
	}
};

#ifdef __KERNELCC__
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char WAVEFRONT_COMPLETE_DEFERRED_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) WavefrontCompleteDeferredPaths(bool route_by_family)
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline WavefrontCompleteDeferredPaths(HIPRTRenderData render_data, unsigned int queue_slot, bool route_by_family = false)
#endif // #ifdef __KERNELCC__
{
	using KernelMaterial =
		typename EffectiveMaterialFor<static_cast<BSDFModel>(BSDFKernelModel), static_cast<KernelMaterialSpecialization>(KERNEL_MATERIAL_SPECIALIZATION)>::Type;

#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(WAVEFRONT_COMPLETE_DEFERRED_RENDER_DATA);

#if WAVEFRONT_DEFERRED_COMPLETION_ROUTED_BY_MATERIAL_FAMILY == KERNEL_OPTION_TRUE
	if (route_by_family)
	{
		if (render_data.wavefront_data.material_family_routing_enabled == 0)
			return;

		// One chunk of the material family queues per block, every material family in this launch (WavefrontMaterialFamilyChunks.h)
		wavefront_process_material_family_chunk<WavefrontCompleteFamilyPath>(render_data, blockIdx.x, threadIdx.x);

		return;
	}
#endif // #if WAVEFRONT_DEFERRED_COMPLETION_ROUTED_BY_MATERIAL_FAMILY == KERNEL_OPTION_TRUE

	unsigned int queue_slot	  = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int queue_stride = gridDim.x * blockDim.x;
#else  // #ifdef __KERNELCC__
	unsigned int queue_stride = render_data.wavefront_data.path_capacity;
#endif // #ifdef __KERNELCC__

	unsigned int family_queue_base = 0;
	unsigned int queue_count	   = hippt::atomic_fetch_add(render_data.wavefront_data.queue_counts[WAVEFRONT_COMPLETION_QUEUE_INDEX], 0u);

	if (route_by_family)
	{
		if (render_data.wavefront_data.material_family_routing_enabled == 0)
			return;

		unsigned int material_family = KERNEL_MATERIAL_SPECIALIZATION;
		queue_count					 = render_data.wavefront_data.material_family_counts[material_family];
		family_queue_base			 = material_family * render_data.wavefront_data.path_capacity;
	}

	if (queue_count > render_data.wavefront_data.path_capacity)
		queue_count = render_data.wavefront_data.path_capacity;

	for (; queue_slot < queue_count; queue_slot += queue_stride)
	{
		unsigned int path_index = route_by_family ? render_data.wavefront_data.material_family_indices[family_queue_base + queue_slot]
												  : render_data.wavefront_data.path_queues[WAVEFRONT_COMPLETION_QUEUE_INDEX][queue_slot];
		if (path_index >= render_data.wavefront_data.path_capacity)
			continue;

		if (route_by_family)
		{
			unsigned int path_flags = render_data.wavefront_data.path_state_flags[path_index];
			if (!(path_flags & WAVEFRONT_PATH_STATE_TERMINAL) && (path_flags & WAVEFRONT_PATH_STATE_INTERSECTION_FOUND))
				continue;
		}

		wavefront_complete_terminated_path<KernelMaterial>(render_data, path_index);
	}
}

#endif // #ifndef KERNELS_WAVEFRONT_COMPLETE_DEFERRED_PATHS_H

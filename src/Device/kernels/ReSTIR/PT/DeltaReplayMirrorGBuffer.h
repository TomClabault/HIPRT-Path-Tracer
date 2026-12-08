/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_DELTA_REPLAY_MIRROR_G_BUFFER_H
#define DEVICE_RESTIR_PT_DELTA_REPLAY_MIRROR_G_BUFFER_H

#ifdef __KERNELCC__
// The mirror ray is traced inline in this kernel (Intersect.h): the kernel traces it from a single call site, and the ray payload, the hit and the
// random number generator of the pixel do not go through scratch memory to reach it
#define TRACE_MAIN_PATH_RAY_INLINING HIPRT_FORCEINLINE
#endif

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Hash.h"
#include "Device/includes/Intersect.h"
#include "Device/includes/LightSampling/Envmap.h"
#include "Device/includes/ReSTIR/PT/DeltaReplay.h"
#include "Device/includes/ReSTIR/PT/SpatialTargetFunctionBSDFApproximation.h"
#include "Device/includes/ReSTIR/SPMIS/SPMISUtils.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Radiance of the sky in 'direction' for a BSDF sample through a delta lobe: the deferred BSDF candidate of the initial candidates that misses the scene,
 * whose MIS weight against the light candidates is 1 for a delta lobe (the light candidates cannot sample a delta direction)
 */
HIPRT_DEVICE ColorRGB32F ReSTIR_PT_delta_replay_sky_radiance(const HIPRTRenderData& render_data, const float3_t& direction)
{
	if (render_data.world_settings.ambient_light_type == AmbientLightType::UNIFORM || render_data.bsdfs_data.white_furnace_mode)
		return render_data.world_settings.uniform_light_color;

	if (render_data.world_settings.ambient_light_type == AmbientLightType::ENVMAP)
	{
		float envmap_pdf_solid_angle;

		return envmap_eval(render_data, direction, envmap_pdf_solid_angle);
	}

	return ColorRGB32F(0.0f);
}

/**
 * Mirror G-buffer of the level ReSTIRPTDeltaReplaySettings::current_level = k of the delta replay shift (DeltaReplay.h), launched with the render data
 * of that level: render_data.g_buffer is the mirror G-buffer of level k (written here) and the SPMIS buffers are those of level k (the hash of every
 * valid mirror point is inserted here). Reads the G-buffer of level k - 1 (the primary one for k = 1). Also adds the exact value of the delta chains
 * that end at this level (emission of the mirror point, or the sky when the mirror ray misses).
 *
 * One thread per pixel over 8 x 8 blocks: traces one closest-hit ray per pixel whose own path did not take the delta bounce
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
// The kernel does not declare the 64 threads of its 8 x 8 blocks with __launch_bounds__(64): declared, they let the compiler use up to 256 VGPRs,
// enough of which the kernel uses to run at 6 waves per SIMD. Most of its time is its closest-hit ray, which is faster with the 8 waves per SIMD of
// the 192 VGPRs of a 1024-thread block than with fewer spilled registers
GLOBAL_KERNEL_SIGNATURE(void) ReSTIR_PT_DeltaReplayMirrorGBuffer()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_DeltaReplayMirrorGBuffer(HIPRTRenderData render_data, int x, int y)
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

	int level							 = delta_replay.current_level;
	GBufferDevice& mirror_g_buffer		 = render_data.g_buffer;
	const GBufferDevice& origin_g_buffer = delta_replay.g_buffers[level - 1];
	ColorRGB32F* delta_factors			 = delta_replay.delta_factors[level - 1];

	// Invalid until a mirror point is found
	mirror_g_buffer.first_hit_prim_index[pixel_index] = -1;
	delta_factors[pixel_index]						  = ColorRGB32F(0.0f);
	if (level == 1)
		delta_replay.exact_radiance[pixel_index] = ColorRGB32F(0.0f);

	// The hit of the own path's delta bounce of this level, written by the initial candidates of this frame only when the path took it: read, then
	// cleared for the next frame
	ReSTIRPTDeltaReplayOwnHit own_hit = delta_replay.own_hits[level - 1][pixel_index];
	if (own_hit.primitive_index >= 0)
		delta_replay.own_hits[level - 1][pixel_index].primitive_index = -1;

	if (!render_data.aux_buffers.pixel_active[pixel_index] || origin_g_buffer.first_hit_prim_index[pixel_index] == -1)
		return;

	// Measurement of the automatic switch: pixels with a primary hit
	if (level == 1)
		hippt::atomic_fetch_add(&delta_replay.frame_counters[1], 1u);

	// Alpha tests of the mirror ray and the dispersion wavelength of the volume states: their own generator, the seed chain of the pixel is not touched
	Xorshift32Generator random_number_generator(wang_hash(render_data.get_updated_random_seed(pixel_index) ^ (0x9E3779B9u * static_cast<unsigned int>(level))));

	// The vertex of the delta bounce of this level, evaluated as the path tracing evaluated it: the primary hit with the packed primary G-buffer that the
	// paths start from, a mirror point (level > 1) with the full precision normals and material of its hit. The delta factor and the mirror direction are
	// then those of the own paths that took the bounce
	ReSTIRPTSurface origin_surface;
	if (level == 1)
		origin_surface = ReSTIR_PT_delta_replay_get_surface(render_data, origin_g_buffer, pixel_index, random_number_generator);
	else
		origin_surface = ReSTIR_PT_delta_replay_get_full_precision_surface(render_data, origin_g_buffer, pixel_index, random_number_generator);
	if (origin_surface.ray_volume_state.inside_material)
		// The reflection lobes of a surface seen from inside an object are not the ones the shift replays
		return;

	BSDFIncidentLightInfo delta_label = ReSTIR_PT_delta_replay_smooth_reflection_label(origin_surface.material);
	if (delta_label == BSDFIncidentLightInfo::NO_INFO)
		// No perfectly smooth reflection lobe: no delta class at this pixel
		return;

	// The own path's hit when the path took the delta bounce here, the mirror direction otherwise
	bool own_hit_valid = own_hit.primitive_index >= 0;

	float3_t direction;
	if (own_hit_valid)
		direction = hippt::normalize(own_hit.position - origin_surface.shading_point);
	else
		direction = reflect_ray(origin_surface.view_direction, origin_surface.shading_normal);

	ColorRGB32F delta_factor = ReSTIR_PT_delta_replay_delta_factor(render_data, origin_surface, delta_label, direction, random_number_generator);
	if (level > 1)
		delta_factor *= delta_replay.delta_factors[level - 2][pixel_index];

	// A zero delta factor where the own path took the delta bounce: the delta lobe is zero along it here, the samples of this level are dropped by the
	// split kernel
	if (!(delta_factor.luminance() > 0.0f))
		return;

	// Written whether the mirror ray hits or not: the exact value of a chain that ends on the sky is counted at this level
	delta_factors[pixel_index] = delta_factor;

	HitInfo hit_info;
	DeviceUnpackedPrincipledFullMaterial hit_material;
	bool hit_found;

	if (own_hit_valid)
	{
		hit_info.inter_point		 = own_hit.position;
		hit_info.primitive_index	 = own_hit.primitive_index;
		hit_info.texcoords			 = own_hit.texcoords;
		hit_info.shading_normal		 = own_hit.shading_normal.unpack();
		hit_info.geometric_normal	 = own_hit.geometric_normal.unpack();
		hit_info.geometry_backfacing = own_hit.geometry_backfacing;

		hit_material = get_intersection_material(render_data, render_data.buffers.material_indices[hit_info.primitive_index], hit_info.texcoords);
		hit_found	 = true;
	}
	else
	{
		hiprtRay mirror_ray;
		mirror_ray.origin	 = origin_surface.shading_point;
		mirror_ray.direction = direction;

		// The volume state after a reflection from outside: outside
		RayPayload ray_payload;
		hit_found	 = trace_main_path_ray(render_data, mirror_ray, ray_payload, hit_info, origin_surface.primitive_index, random_number_generator);
		hit_material = ray_payload.material;
	}

	// The delta bounce of level 1 is the BSDF sample of the primary hit: its emission is direct lighting, as in the initial candidates
	bool chain_emission_counted = level > 1 || render_data.render_settings.enable_direct_lighting;

	if (!hit_found)
	{
		if (chain_emission_counted)
			delta_replay.exact_radiance[pixel_index] += delta_factor * ReSTIR_PT_delta_replay_sky_radiance(render_data, direction);

		return;
	}

	// Emission of the mirror point: the end of the delta chain, same one-sided test as the BSDF candidates of the initial candidates
	ColorRGB32F hit_emission = hit_material.get_emission();
	if (chain_emission_counted && !hit_emission.is_black() && compute_cosine_term_at_light_source(hit_info.original_geometric_normal(), -direction) > 0.0f)
		delta_replay.exact_radiance[pixel_index] += delta_factor * hit_emission;

	// The mirror G-buffer entry, as CameraRays writes the primary one. The view origin first: the target function BSDF approximation flags read it
	mirror_g_buffer.view_origins[pixel_index]		  = origin_surface.shading_point;
	mirror_g_buffer.primary_hit_position[pixel_index] = hit_info.inter_point;
	mirror_g_buffer.geometric_normals[pixel_index].pack(hit_info.geometric_normal);

	DevicePackedEffectiveMaterial packed_material = DevicePackedEffectiveMaterial::pack(hit_material);
	mirror_g_buffer.materials[pixel_index]		  = packed_material;

	Octahedral24BitNormalPadded32b packed_shading_normal = Octahedral24BitNormalPadded32b::pack_static(hit_info.shading_normal);

	unsigned char target_function_bsdf_approximation_pixel_flags = 0;
	if (ReSTIR_PT_target_function_bsdf_approximation_enabled(render_data))
		target_function_bsdf_approximation_pixel_flags = ReSTIR_PT_target_function_bsdf_approximation_pixel_flags(
			render_data, pixel_index, packed_material.unpack(), hit_info.inter_point, packed_shading_normal.unpack(), hit_info.primitive_index);

	packed_shading_normal.set_padding(target_function_bsdf_approximation_pixel_flags);
	mirror_g_buffer.shading_normals[pixel_index]	  = packed_shading_normal;
	mirror_g_buffer.first_hit_prim_index[pixel_index] = hit_info.primitive_index;

	// The SPMIS cell of the mirror point, in the SPMIS buffers of this level. A pixel whose delta factor is below the reuse threshold has no cell: no
	// domain holds it and the pass of the level outputs its own sample
	bool reused = delta_factor.luminance() >= delta_replay.min_delta_factor;
	if (reused)
	{
		ReSTIR_PT_spmis_insert_pixel_hash(render_data, static_cast<int>(x), static_cast<int>(y), hit_info.inter_point, hit_info.geometric_normal);

		// Measurement of the automatic switch: pixels with a reused level-1 mirror point
		if (level == 1)
			hippt::atomic_fetch_add(&delta_replay.frame_counters[0], 1u);
	}
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_DELTA_REPLAY_MIRROR_G_BUFFER_H

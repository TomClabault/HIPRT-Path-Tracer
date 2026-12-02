/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_DELTA_REPLAY_H
#define DEVICE_RESTIR_PT_DELTA_REPLAY_H

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"

#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
// Trailing parameters of ReSTIR_PT_add_candidate() and the arguments that the wavefront initial candidates pass to them: the number of delta bounces
// of the path before the vertex of the candidate, the class of the candidate and the buffer of the classes of the selected candidates (nullptr: no class
// is written). Nothing without the shift, whose call sites then compile without these arguments
#define RESTIR_PT_DELTA_REPLAY_CANDIDATE_PARAMETERS                                                                                                            \
	, int rc_bounce_offset = 0, unsigned int delta_replay_class = 0, unsigned int *delta_replay_sample_classes = nullptr
#define RESTIR_PT_DELTA_REPLAY_CANDIDATE_ARGUMENTS(rc_bounce_offset_value, delta_replay_class_value, delta_replay_sample_classes_value)                        \
	, rc_bounce_offset_value, delta_replay_class_value, delta_replay_sample_classes_value

// Trailing parameter and argument of the candidate functions of the wavefront initial candidates: the number of delta bounces of the path before the
// vertex. Nothing without the shift
#define RESTIR_PT_DELTA_REPLAY_LEVEL_PARAMETER , int delta_replay_level
#define RESTIR_PT_DELTA_REPLAY_LEVEL_ARGUMENT  , delta_replay_level
#else
#define RESTIR_PT_DELTA_REPLAY_CANDIDATE_PARAMETERS
#define RESTIR_PT_DELTA_REPLAY_CANDIDATE_ARGUMENTS(rc_bounce_offset_value, delta_replay_class_value, delta_replay_sample_classes_value)
#define RESTIR_PT_DELTA_REPLAY_LEVEL_PARAMETER
#define RESTIR_PT_DELTA_REPLAY_LEVEL_ARGUMENT
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE

// The whole shift, its includes too, is only compiled with the ReSTIR_PT_DeltaReplayShift kernel option
#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/Intersect.h"
#include "Device/includes/LightSampling/PDFConversion.h"
#include "Device/includes/ReSTIR/PT/MultiSampleOutput.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"
#include "Device/includes/ReSTIR/PT/Utils.h"
#include "Device/includes/ReSTIR/Surface.h"
#include "Device/includes/Sampling.h"

#include "HostDeviceCommon/RenderData.h"
#include "HostDeviceCommon/TypeTraits.h"

/**
 * Delta replay shift of the union domain reuse of ReSTIR PT (ReSTIRPTDeltaReplaySettings, ReSTIR_PT_DeltaReplayShift kernel option).
 *
 * A path whose primary hit x1 took a perfectly smooth reflection lobe has a zero integrand under the reconnection shift at x2 at every other pixel
 * (a delta lobe is zero off its mirror direction), so the reconnection shift keeps it at its pixel. The delta replay shift moves such a path to a receiver
 * by replaying the delta bounce at the receiver: the receiver's own mirror direction, whatever the path, then reconnects at the vertex after the first
 * vertex past the delta bounces. Up to RESTIR_PT_DELTA_REPLAY_MAX_LEVELS consecutive delta bounces are replayed.
 *
 * Lobe classes. The path space of a pixel is split by the lobes the BSDF samples took at its first vertices:
 *	- continuous (class 0): a continuous lobe at x1, or a light sample of x1. The union domain reuse with the reconnection shift, unchanged
 *	- level k: a perfectly smooth reflection lobe at x1 .. x_k and a continuous lobe (or a light sample) at x_{k+1}. The direction of every delta
 *	  bounce is fixed by the pixel, so these paths are paths of the "virtual pixel" whose primary hit is the mirror point x_{k+1}' of the pixel, seen
 *	  from x_k', times the product F of the delta factors (the delta lobes' albedo along their mirror directions)
 *	- exact: the delta chain ends on an emitter or on the sky. No free dimension: its value F Le(x_{k+1}') is computed exactly per pixel
 * Delta and continuous lobes integrate over different measures (a delta lobe is zero off its mirror direction, a continuous lobe has no mass on it),
 * so each class is an integral of its own and the pixel estimate is the sum of the estimates of its classes: no posterior factor is needed, and a
 * receiver whose material has no perfectly smooth reflection lobe simply has no level-1 class.
 *
 * Mirror G-buffers. The mirror point x_{k+1}' of every pixel is stored in the G-buffer format (ReSTIRPTDeltaReplaySettings::g_buffers[k]): packed
 * material, normals with the target function BSDF approximation flags, lobe record, primitive, position and the view origin x_k'. It is the hit of the
 * pixel's own path at that bounce when the path took the delta lobe there (so that the own sample lies on the path of its own mirror point), the hit of
 * a mirror ray otherwise. With these, a delta-replay shift between two pixels is an ordinary reconnection shift between their mirror points: the
 * union domain reuse runs unchanged on the virtual pixels of each level, with the G-buffer, the SPMIS buffers, the input and the output of the level in
 * the render data (ReSTIRPTDeltaReplaySettings::current_level). Its Jacobians are the reconnection Jacobians at the reconnection vertex x_{k+2}, its
 * MIS weights the generalized balance heuristic over the virtual pixels of the domain, the composition of two shifts is the direct shift.
 *
 * Precision of the mirror points. The packed normals and material of a mirror G-buffer are only used where an approximation keeps the estimator unbiased:
 * the target functions and MIS weights of the passes (any target function with the support of the integrand). Wherever the integrand itself is
 * evaluated at a mirror point (the shading of the levels, the delta factor and mirror direction of the next level), the mirror point gets the full
 * precision normals and the full material of its hit (ReSTIR_PT_delta_replay_get_full_precision_surface()), as the path tracing evaluates a hit: the
 * packed material quantizes its colors to 8 bits (a dark base color is off by up to tens of percent) and the packed normals move a narrow glossy lobe, so a
 * sample shaded with them would be weighted by a UCW computed for another function: the reflections of dark objects in a mirror would come out darker.
 *
 * Samples. The initial candidates record the reconnection vertex of a level-k path at x_{k+2} (the reconnection bounce shifted by k) and the class of
 * the selected candidate (ReSTIRPTDeltaReplaySettings::sample_classes); paths, candidates and resampling are unchanged. Their target function keeps the
 * delta values of the engine (DELTA_DISTRIBUTION_HIGH_VALUE x F per delta bounce): the UCW of the virtual pixel is the stored UCW times
 * DELTA_DISTRIBUTION_HIGH_VALUE^k, its target function the full target function at the own mirror point (split kernel).
 *
 * Shading: radiance = reconnection shift shading (class 0 at x1) + exact delta chains + sum over the levels of F_k x contribution of the level-k output
 * reservoir at x_{k+1}'.
 *
 * Temporal reuse and several spatial passes do not use the union domain reuse: the host never enables the shift with them, the initial candidates
 * then keep the reconnection vertex of the reconnection shift for every path
 */

/**
 * True when the delta replay shift is used for this frame: the host only sets the path levels buffer when the union domain reuse runs and the
 * automatic switch (ReSTIRPTDeltaReplaySettings::auto_minimum_reused_share) keeps the shift on
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_delta_replay_enabled(const HIPRTRenderData& render_data)
{
	return render_data.render_settings.restir_pt_settings.delta_replay.path_levels != nullptr;
}

HIPRT_DEVICE HIPRT_INLINE int ReSTIR_PT_delta_replay_levels(const HIPRTRenderData& render_data)
{
	return hippt::clamp(1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS, render_data.render_settings.restir_pt_settings.delta_replay.levels);
}

/**
 * Buffer of the classes of the selected initial candidates when the shift is used, nullptr otherwise (ReSTIR_PT_add_candidate() then writes no class)
 */
HIPRT_DEVICE HIPRT_INLINE unsigned int* ReSTIR_PT_delta_replay_sample_classes(const HIPRTRenderData& render_data)
{
	return ReSTIR_PT_delta_replay_enabled(render_data) ? render_data.render_settings.restir_pt_settings.delta_replay.sample_classes : nullptr;
}

/**
 * True when the BSDF sample of 'material' with the lobe 'incident_light_info' took a perfectly smooth reflection lobe: the delta bounces that the shift
 * replays. Retro reflection and glass refraction are not mirror reflections: their paths stay in the continuous class
 */
template <typename MaterialType>
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_delta_replay_smooth_reflection_sampled(const MaterialType& material, BSDFIncidentLightInfo incident_light_info)
{
	if constexpr (hippt::is_same_v<MaterialType, DeviceUnpackedPrincipledFullMaterial>)
	{
		if (incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_COAT_LOBE)
			return MaterialUtils::is_perfectly_smooth(material.coat_roughness);

		if (incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SECOND_METAL_LOBE)
			return MaterialUtils::is_perfectly_smooth(material.second_roughness);

		if (incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_FIRST_METAL_LOBE ||
			incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SPECULAR_LOBE ||
			incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_GLASS_REFLECT_LOBE)
			return MaterialUtils::is_perfectly_smooth(material.roughness);

		return false;
	}
	else if constexpr (hippt::is_same_v<MaterialType, DevicePrincipledGlassMaterial>)
		return incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_GLASS_REFLECT_LOBE &&
			   MaterialUtils::is_perfectly_smooth(material.roughness);
	else if constexpr (hippt::is_same_v<MaterialType, DevicePrincipledSingleMetallicMaterial>)
		return incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_FIRST_METAL_LOBE &&
			   MaterialUtils::is_perfectly_smooth(material.roughness);
	else if constexpr (hippt::is_same_v<MaterialType, DevicePrincipledSpecularDiffuseMaterial>)
		return incident_light_info == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SPECULAR_LOBE &&
			   MaterialUtils::is_perfectly_smooth(material.roughness);
	else
	{
		(void)material;
		(void)incident_light_info;

		return false;
	}
}

/**
 * The lobe label with which the BSDF of 'material' evaluates all its perfectly smooth reflection lobes along their mirror direction (any label of a
 * perfectly smooth lobe triggers the delta value of every perfectly smooth lobe of the material,
 * DeviceUnpackedPrincipledFullMaterial::is_specular_delta_reflection_sampled()). NO_INFO when the material has none: no delta class at this pixel
 */
HIPRT_DEVICE HIPRT_INLINE BSDFIncidentLightInfo ReSTIR_PT_delta_replay_smooth_reflection_label(const DeviceUnpackedPrincipledFullMaterial& material)
{
#if BSDFKernelModel == BSDF_PRINCIPLED
	if (material.coat > 0.0f && MaterialUtils::is_perfectly_smooth(material.coat_roughness))
		return BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_COAT_LOBE;

	if (material.metallic > 0.0f && material.second_roughness_weight < 1.0f && MaterialUtils::is_perfectly_smooth(material.roughness))
		return BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_FIRST_METAL_LOBE;

	if (material.metallic > 0.0f && material.second_roughness_weight > 0.0f && MaterialUtils::is_perfectly_smooth(material.second_roughness))
		return BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SECOND_METAL_LOBE;

	if (material.specular_transmission > 0.0f && MaterialUtils::is_perfectly_smooth(material.roughness))
		return BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_GLASS_REFLECT_LOBE;

	if (material.specular > 0.0f && MaterialUtils::is_perfectly_smooth(material.roughness))
		return BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SPECULAR_LOBE;
#else
	(void)material;
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

	return BSDFIncidentLightInfo::NO_INFO;
}

/**
 * Delta factor of the perfectly smooth reflection lobes of 'surface' toward 'direction' (their mirror direction): the BSDF times the cosine with the
 * delta label, divided by the engine's delta value. Every term of the BSDF that is not a delta lobe is below DELTA_DISTRIBUTION_HIGH_VALUE^-1 of it
 */
HIPRT_DEVICE HIPRT_INLINE ColorRGB32F ReSTIR_PT_delta_replay_delta_factor(const HIPRTRenderData& render_data,
																		  const ReSTIRPTSurface& surface,
																		  BSDFIncidentLightInfo delta_label,
																		  const float3_t& direction,
																		  Xorshift32Generator& random_number_generator)
{
	RayVolumeState volume_state					  = surface.ray_volume_state;
	DeviceUnpackedPrincipledFullMaterial material = surface.material;

	float bsdf_pdf;
	BSDFContext bsdf_context(surface.view_direction, surface.shading_normal, surface.geometric_normal, direction, delta_label, volume_state, false, material,
							 0.0f);
	ColorRGB32F bsdf_value = bsdf_dispatcher_eval(render_data, bsdf_context, bsdf_pdf, random_number_generator);
	if (!(bsdf_pdf > 0.0f))
		return ColorRGB32F(0.0f);

	return bsdf_value * (hippt::abs(hippt::dot(direction, surface.shading_normal)) / MaterialConstants::DELTA_DISTRIBUTION_HIGH_VALUE);
}

/**
 * get_pixel_surface() for the G-buffer 'g_buffer' (a mirror G-buffer of the shift or the primary one), whatever the G-buffer of the render data
 */
HIPRT_DEVICE HIPRT_INLINE ReSTIRPTSurface ReSTIR_PT_delta_replay_get_surface(const HIPRTRenderData& render_data,
																			 const GBufferDevice& g_buffer,
																			 int pixel_index,
																			 Xorshift32Generator& random_number_generator)
{
	ReSTIRPTSurface surface;

	surface.material		= g_buffer.materials[pixel_index].unpack();
	surface.primitive_index = g_buffer.first_hit_prim_index[pixel_index];
	surface.ray_volume_state.reconstruct_first_hit(surface.material, render_data.buffers.material_indices, surface.primitive_index, random_number_generator);

	surface.view_direction	 = g_buffer.get_view_direction(render_data.current_camera.position, pixel_index);
	surface.shading_normal	 = g_buffer.shading_normals[pixel_index].unpack();
	surface.geometric_normal = g_buffer.geometric_normals[pixel_index].unpack();
	surface.shading_point	 = g_buffer.primary_hit_position[pixel_index];

	return surface;
}

/**
 * The mirror point of 'g_buffer' (a mirror G-buffer of the shift) at 'pixel_index' with the full precision normals and the full material of its hit,
 * computed from its primitive and position as the path tracing computes them for a hit (trace_main_path_ray(), get_intersection_material()): the surface
 * at which the integrand of the virtual pixel is evaluated. Its texcoords are interpolated from the position, the mirror G-buffer does not store them
 */
HIPRT_DEVICE HIPRT_INLINE ReSTIRPTSurface ReSTIR_PT_delta_replay_get_full_precision_surface(const HIPRTRenderData& render_data,
																							const GBufferDevice& g_buffer,
																							int pixel_index,
																							Xorshift32Generator& random_number_generator)
{
	ReSTIRPTSurface surface;

	surface.primitive_index = g_buffer.first_hit_prim_index[pixel_index];
	surface.shading_point	= g_buffer.primary_hit_position[pixel_index];
	surface.view_direction	= g_buffer.get_view_direction(render_data.current_camera.position, pixel_index);

	float2_t texcoords = get_texcoords_at_point(render_data, surface.primitive_index, surface.shading_point);

	HitInfo hit_info;
	get_surface_normals_at_point(render_data, surface.primitive_index, surface.shading_point, texcoords, surface.view_direction, hit_info);

	surface.shading_normal	 = hit_info.shading_normal;
	surface.geometric_normal = hit_info.geometric_normal;
	surface.material		 = get_intersection_material(render_data, render_data.buffers.material_indices[surface.primitive_index], texcoords);
	surface.ray_volume_state.reconstruct_first_hit(surface.material, render_data.buffers.material_indices, surface.primitive_index, random_number_generator);

	return surface;
}

/**
 * Reservoir of a pixel without a sample: zero weight, confidence 1 as every initial candidates reservoir (the domain confidence sums count every pixel)
 */
HIPRT_DEVICE HIPRT_INLINE ReSTIRPTReservoir ReSTIR_PT_delta_replay_empty_reservoir()
{
	ReSTIRPTReservoir reservoir;
	reservoir.confidence = 1;

	return reservoir;
}

/**
 * Records the hit 'closest_hit_info' of the pixel's own path as the mirror point of level 'level' (the delta bounce of the path that found it was the
 * bounce level - 1)
 */
HIPRT_DEVICE HIPRT_INLINE void ReSTIR_PT_delta_replay_store_own_hit(const HIPRTRenderData& render_data,
																	unsigned int pixel_index,
																	int level,
																	const HitInfo& closest_hit_info)
{
	ReSTIRPTDeltaReplayOwnHit own_hit;
	own_hit.position		= closest_hit_info.inter_point;
	own_hit.primitive_index = closest_hit_info.primitive_index;
	own_hit.texcoords		= closest_hit_info.texcoords;
	own_hit.shading_normal.pack(closest_hit_info.shading_normal);
	own_hit.geometric_normal.pack(closest_hit_info.geometric_normal);
	own_hit.geometry_backfacing = closest_hit_info.geometry_backfacing;

	render_data.render_settings.restir_pt_settings.delta_replay.own_hits[level - 1][pixel_index] = own_hit;
}

/**
 * Contribution of the sample of 'reservoir' at 'surface' (a mirror point of the shift), without the emission of the surface: the shading of
 * ReSTIR_PT_Shading at a primary hit, with full precision normals at the reconnection vertex
 */
HIPRT_DEVICE HIPRT_INLINE ColorRGB32F ReSTIR_PT_delta_replay_shade_sample(const HIPRTRenderData& render_data,
																		  const ReSTIRPTReservoir& reservoir,
																		  ReSTIRPTSurface& surface,
																		  Xorshift32Generator& random_number_generator)
{
	if (!(reservoir.UCW > 0.0f))
		return ColorRGB32F(0.0f);

	float3_t to_light_direction_visible_point;
	if (reservoir.sample.is_envmap_path())
		to_light_direction_visible_point = reservoir.sample.rc_vertex;
	else
		to_light_direction_visible_point = hippt::normalize(reservoir.sample.rc_vertex - surface.shading_point);

	float bsdf_pdf_visible_point;
	BSDFContext visible_point_context(surface.view_direction, surface.shading_normal, surface.geometric_normal, to_light_direction_visible_point,
									  const_cast<BSDFIncidentLightInfo&>(reservoir.sample.incident_light_info_at_visible_point), surface.ray_volume_state,
									  false, surface.material, 0.0f);
	ColorRGB32F bsdf_visible_point = bsdf_dispatcher_eval(render_data, visible_point_context, bsdf_pdf_visible_point, random_number_generator);
	if (!(bsdf_pdf_visible_point > 0.0f))
		return ColorRGB32F(0.0f);

	ColorRGB32F visible_point_throughput = bsdf_visible_point * hippt::abs(hippt::dot(to_light_direction_visible_point, surface.shading_normal));

	ColorRGB32F sample_point_throughput = ColorRGB32F(1.0f);

	if (!reservoir.sample.di_sample)
	{
		float3_t view_direction					 = hippt::normalize(surface.shading_point - reservoir.sample.rc_vertex);
		float3_t to_light_direction_sample_point = reservoir.sample.rc_vertex_incident_light_direction;

		HitInfo rc_vertex_hit_info;
		get_surface_normals_at_point(render_data, reservoir.sample.rc_vertex_primitive_index, reservoir.sample.rc_vertex,
									 make_float2(reservoir.sample.rc_vertex_texcoords_u, reservoir.sample.rc_vertex_texcoords_v), view_direction,
									 rc_vertex_hit_info);

		int rc_vertex_material_index = render_data.buffers.material_indices[reservoir.sample.rc_vertex_primitive_index];

		RayVolumeState volume_state = surface.ray_volume_state;
		ReSTIR_PT_update_volume_state_for_sample_point(render_data, volume_state, surface.material, reservoir.sample.incident_light_info_at_visible_point,
													   rc_vertex_material_index);

		DeviceUnpackedPrincipledFullMaterial rc_vertex_material = get_intersection_material(
			render_data, rc_vertex_material_index, make_float2(reservoir.sample.rc_vertex_texcoords_u, reservoir.sample.rc_vertex_texcoords_v));
		BSDFContext sample_point_context(
			view_direction, rc_vertex_hit_info.shading_normal, rc_vertex_hit_info.geometric_normal, to_light_direction_sample_point,
			const_cast<BSDFIncidentLightInfo&>(reservoir.sample.incident_light_info_at_sample_point), volume_state, false, rc_vertex_material, 0.0f);

		float trash_pdf;
		ColorRGB32F bsdf_sample_point = bsdf_dispatcher_eval(render_data, sample_point_context, trash_pdf, random_number_generator);
		sample_point_throughput		  = bsdf_sample_point * hippt::abs(hippt::dot(to_light_direction_sample_point, rc_vertex_hit_info.shading_normal));
	}

	// Same backfacing light test as ReSTIR_PT_Shading and the target function
	bool backfacing_light =
		!reservoir.sample.is_envmap_path() && reservoir.sample.di_sample &&
		compute_cosine_term_at_light_source(reservoir.sample.rc_vertex_geometric_normal.unpack(), -to_light_direction_visible_point) <= 0.0f;
	if (backfacing_light)
		return ColorRGB32F(0.0f);

	return visible_point_throughput * sample_point_throughput * reservoir.sample.rc_vertex_incident_radiance * reservoir.UCW;
}

/**
 * Radiance that the delta classes of the pixel add to the shading of its continuous class: the exact delta chains plus, for every level whose mirror point is
 * valid, the delta factor times the contribution of the level's output reservoir at the mirror point
 */
HIPRT_DEVICE HIPRT_INLINE ColorRGB32F ReSTIR_PT_delta_replay_shade_pixel(const HIPRTRenderData& render_data,
																		 unsigned int pixel_index,
																		 Xorshift32Generator& random_number_generator)
{
	const ReSTIRPTDeltaReplaySettings& delta_replay = render_data.render_settings.restir_pt_settings.delta_replay;

	ColorRGB32F radiance = delta_replay.exact_radiance[pixel_index];

	int levels = ReSTIR_PT_delta_replay_levels(render_data);
	for (int level = 1; level <= levels; level++)
	{
		// A level is only valid where the previous one is
		if (delta_replay.g_buffers[level].first_hit_prim_index[pixel_index] == -1)
			break;

		ColorRGB32F delta_factor = delta_replay.delta_factors[level - 1][pixel_index];

		const ReSTIRPTReservoir& level_reservoir = delta_replay.level_output_reservoirs[level - 1][pixel_index];
		if (!(level_reservoir.UCW > 0.0f))
			continue;

		// The integrand of the level is evaluated at the mirror point with the full precision normals and material of its hit
		ReSTIRPTSurface mirror_surface =
			ReSTIR_PT_delta_replay_get_full_precision_surface(render_data, delta_replay.g_buffers[level], pixel_index, random_number_generator);

#if ReSTIR_PT_MultiSampleOutput == KERNEL_OPTION_TRUE
		// Multi-sample output of the pass of the level (MultiSampleOutput.h): every candidate of its final resampling at the mirror point
		if (ReSTIR_PT_multi_sample_output_shades_pass(render_data, level))
		{
			ReSTIRPTMultiSampleOutputVisiblePoint multi_sample_surface(mirror_surface.material, mirror_surface.ray_volume_state, mirror_surface.view_direction,
																	   mirror_surface.shading_normal, mirror_surface.geometric_normal,
																	   mirror_surface.shading_point);

			ColorRGB32F multi_sample_radiance;
			if (ReSTIR_PT_multi_sample_output_shade(render_data, level, delta_replay.level_input_reservoirs[level - 1], multi_sample_surface, pixel_index,
													random_number_generator, multi_sample_radiance))
			{
				radiance += delta_factor * multi_sample_radiance;

				continue;
			}
		}
#endif // #if ReSTIR_PT_MultiSampleOutput == KERNEL_OPTION_TRUE

		radiance += delta_factor * ReSTIR_PT_delta_replay_shade_sample(render_data, level_reservoir, mirror_surface, random_number_generator);
	}

	return radiance;
}

#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE

#endif // #ifndef DEVICE_RESTIR_PT_DELTA_REPLAY_H

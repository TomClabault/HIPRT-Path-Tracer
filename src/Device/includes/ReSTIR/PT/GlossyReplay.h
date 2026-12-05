/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_H

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"

// The whole shift, its includes too, is only compiled with the ReSTIR_PT_GlossyReplayShift kernel option
#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/Intersect.h"
#include "Device/includes/LightSampling/PDFConversion.h"
#include "Device/includes/Material.h"
#include "Device/includes/PathTracing.h"
#include "Device/includes/ReSTIR/PT/DeltaReplay.h"
#include "Device/includes/ReSTIR/PT/GlossyReplayPosterior.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"
#include "Device/includes/ReSTIR/PT/Utils.h"
#include "Device/includes/Wavefront/WavefrontMaterialFamilyRouting.h"

#include "HostDeviceCommon/ReSTIR/ReSTIRPTGlossyReplayInput.h"
#include "HostDeviceCommon/RenderData.h"
#include "HostDeviceCommon/TypeTraits.h"

/**
 * Glossy replay shift of the union domain reuse of ReSTIR PT (ReSTIRPTGlossyReplaySettings, ReSTIR_PT_GlossyReplayShift kernel option).
 *
 * The reconnection shift reuses every sample at x2. A sample whose primary hit x1 took a glossy lobe has a direction x1 -> x2 inside a narrow lobe of its
 * pixel: reconnected at another pixel, that direction is almost never inside the lobe of the receiver and the sample is lost. This shift moves such a
 * sample to a receiver by replaying its BSDF sample at x1 through the receiver's BSDF (the same random numbers, the receiver's lobe), tracing the replayed
 * ray to x2' and reconnecting x2' to the sample's x3.
 *
 * Lobe classes. A pixel has a glossy class when its primary hit is shaded with the specular diffuse material family (GGX specular layer over a diffuse
 * lobe) whose specular roughness is below ReSTIRPTGlossyReplaySettings::roughness_threshold and not perfectly smooth, and when its mirror point passes the
 * lobe footprint rule (ReSTIRPTGlossyReplaySettings::footprint_threshold) (glossy pixel, pixel flag RESTIR_PT_GLOSSY_REPLAY_PIXEL_FLAG). At a glossy pixel:
 *	- glossy class: the candidate paths with at least three vertices whose BSDF sample at x1 took the specular lobe. Their reconnection vertex is x3 (the
 *	  reconnection bounces of the initial candidates are shifted by one, as for a delta level of DeltaReplay.h)
 *	- rough class: the other paths, reused by the reconnection shift reuse. The lobe that a path took at x1 is an extra dimension of the path, the rough class
 *	  integrand of a path of the BSDF type (not a DI sample) is its contribution times the rough lobe posterior (share of the diffuse lobe in the sampling
 *	  PDF of x1). The split kernel divides the UCW of such a sample by its own posterior (its distribution is the thinned one of its label), the shading
 *	  multiplies its contribution by the posterior of the shading pixel, the target function BSDF approximation of the reconnection shift reuse takes the
 * analytic posterior (GlossyReplayPosterior.h) The other pixels have no glossy class: the reconnection shift reuse estimates all their paths.
 *
 * Shift of a glossy sample from its pixel to a receiver r (primary sample space at x1): the generator state of the BSDF sample at x1 drives the sampler of
 * r's material (the specular diffuse family sampler of the initial candidates): it gives the direction w_r, the BSDF, the mixture PDF and the lobe. The
 * shift is defined when r's sampler takes the specular lobe and the ray from x1_r along w_r hits a surface x2' without perfectly smooth lobe. x2' then
 * reconnects to the sample's x3, the path after x3 is copied. In the coordinates (random numbers of x1, area at x3), the shift is the identity:
 *
 *		integrand at r:	k_r = BSDF_r(x1) |cos| / PDF_r(w_r) * [BSDF(x2') |cos| BSDF(x3) |cos| L](x2' -> x3) * G(x2', x3)
 *		UCW of the sample at its own pixel in these coordinates: W * PDF_own(w_own) / G(x2_own, x3)
 *
 * with G = |cos at x3| / squared distance (1 for an envmap x3). No posterior: the lobe of a replayed sample is a function of its random numbers. The
 * inverse shift is the same rule from r to the sample's pixel, the shift is a bijection on the glossy class. A glossy sample whose x2 or x3 has a
 * perfectly smooth lobe is not shiftable: its delta measure is not the area measure of the reconnection, it is only estimated at its own pixel.
 * Shifts whose geometry factor ratio G_r / G_own leaves the Jacobian threshold of the reconnection shift (both directions) are not defined either.
 *
 * Reuse of the glossy class at a glossy receiver c (kernels GlossyReplaySelect / Evaluate / Combine), multi-sample output added by the shading:
 *
 *		L(c) = m_c(x_c) k_c(x_c) W_c + (1 / N) sum over the N slots of m_i(y_i) k_c(y_i) W_i UCW_i
 *
 *	- domain D: the glossy pixels of the (2 T + 1)^2 tiles of 16 x 16 pixels around c (clipped to the image), without c, all confidences 1: the other
 *	  pixels have no glossy class, they are not techniques of this integral
 *	- slots: each picks one of K proposals drawn uniformly among the donors of D (pixels with a shiftable glossy sample, per-tile lists), with the
 *	  probability (1 - a) q_k / sum q + a / (eligible count) for the eligible proposals
 *	  (shiftable sample, the replay at c takes the specular lobe: exact zero tests without ray), with the proxy q_k = luminance of the replay factor of
 *	  x1 at c x the own rest of the path of the sample (luminance) x its UCW. UCW_i = |D| / (K x pick probability): with the uniform proposals, the slot
 *	  term is an unbiased estimate of the sum over D
 *	- MIS: the stochastic group-wise weights of SpatialGroupwiseMISWeight.h (groups of 2): the canonical weight from the U-statistic of uniform probes,
 *	  the slot weight with one uniform companion. Every term is the luminance of k at that pixel evaluated exactly (replay, traced ray, visibility of
 *	  x2' -> x3), or the own value of the sample at its own pixel: one function of (sample, pixel) with the exact support of the glossy class there
 */

/**
 * True when 'material' (the material of the material family that shades a primary hit in the initial candidates) has a glossy specular lobe of the
 * shift: the same test in the initial candidates and in the prepass
 */
template <typename MaterialType>
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_glossy_replay_glossy_material(const HIPRTRenderData& render_data, const MaterialType& material)
{
	if constexpr (MaterialTraits<MaterialType>::family == KernelMaterialSpecializationSpecularDiffuse)
		return material.specular > 0.0f && material.anisotropy == 0.0f && !MaterialUtils::is_perfectly_smooth(material.roughness) &&
			   material.roughness < render_data.render_settings.restir_pt_settings.glossy_replay.roughness_threshold;
	else
	{
		(void)render_data;
		(void)material;

		return false;
	}
}

/**
 * True when the primary hit of 'pixel_index' is shaded with the specular diffuse material family in the initial candidates
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_glossy_replay_primary_family_specular_diffuse(const HIPRTRenderData& render_data, unsigned int pixel_index)
{
#if BSDFKernelModel == BSDF_PRINCIPLED && ReSTIRPGEnable == KERNEL_OPTION_FALSE
	if (!render_data.wavefront_data.material_family_routing_enabled)
		return false;

	unsigned int family = wavefront_classify_primary_material_family(render_data.g_buffer.materials[pixel_index]);

	return family == KernelMaterialSpecializationSpecularDiffuse;
#else
	(void)render_data;
	(void)pixel_index;

	return false;
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED && ReSTIRPGEnable == KERNEL_OPTION_FALSE
}

/**
 * True when 'material' has a perfectly smooth lobe (reflection or transmission): a vertex there may have taken a delta lobe
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_glossy_replay_smooth_material(const DeviceUnpackedPrincipledFullMaterial& material)
{
	return ReSTIR_PT_delta_replay_smooth_reflection_label(material) != BSDFIncidentLightInfo::NO_INFO ||
		   (material.specular_transmission > 0.0f && MaterialUtils::is_perfectly_smooth(material.roughness));
}

/**
 * Primary hit of a glossy pixel, as the initial candidates shade it
 */
struct ReSTIRPTGlossyReplayPrimary
{
	HitInfo hit_info;
	float3_t view_direction;
	RayVolumeState volume_state;
	ReSTIRPTGlossyReplayMaterial material;
};

HIPRT_DEVICE void ReSTIR_PT_glossy_replay_load_primary(const HIPRTRenderData& render_data,
													   unsigned int pixel_index,
													   ReSTIRPTGlossyReplayPrimary& primary,
													   Xorshift32Generator& random_number_generator)
{
	primary.hit_info.inter_point	  = render_data.g_buffer.primary_hit_position[pixel_index];
	primary.hit_info.shading_normal	  = render_data.g_buffer.shading_normals[pixel_index].unpack();
	primary.hit_info.geometric_normal = render_data.g_buffer.geometric_normals[pixel_index].unpack();
	primary.hit_info.primitive_index  = render_data.g_buffer.first_hit_prim_index[pixel_index];

	primary.view_direction = render_data.g_buffer.get_view_direction(render_data.current_camera.position, pixel_index);

	load_effective_material(render_data.g_buffer.materials[pixel_index], primary.material);

	DeviceUnpackedPrincipledFullMaterial full_material = render_data.g_buffer.materials[pixel_index].unpack();
	primary.volume_state.reconstruct_first_hit(full_material, render_data.buffers.material_indices, primary.hit_info.primitive_index, random_number_generator);
}

/**
 * Replay of the BSDF sample of x1 drawn from the generator state 'bsdf_seed' at the primary hit 'primary': the code path of the initial candidates
 * (path_tracing_sample_bsdf_next_indirect_bounce() with the specular diffuse family material). Returns false when the sample leaves the glossy class (another
 * lobe, failed sample). 'out_factor' is BSDF * cosine / PDF, 'out_volume_state' the volume state after the sample
 */
HIPRT_DEVICE bool ReSTIR_PT_glossy_replay_sample(const HIPRTRenderData& render_data,
												 const ReSTIRPTGlossyReplayPrimary& primary,
												 unsigned int bsdf_seed,
												 float3_t& out_direction,
												 ColorRGB32F& out_factor,
												 float& out_pdf,
												 RayVolumeState& out_volume_state)
{
	RayPayloadT<ReSTIRPTGlossyReplayMaterial> ray_payload;
	ray_payload.volume_state = primary.volume_state;
	ray_payload.material	 = primary.material;

	Xorshift32Generator bsdf_random_number_generator(bsdf_seed);

	ColorRGB32F bsdf_color;
	BSDFIncidentLightInfo incident_light_info = BSDFIncidentLightInfo::NO_INFO;
	path_tracing_sample_bsdf_next_indirect_bounce(const_cast<HIPRTRenderData&>(render_data), ray_payload, ray_payload.material, primary.hit_info,
												  primary.view_direction, bsdf_color, out_direction, out_pdf, bsdf_random_number_generator,
												  incident_light_info);

	if (!(out_pdf > 0.0f) || incident_light_info != BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SPECULAR_LOBE)
		return false;

	out_factor		 = bsdf_color * (hippt::abs(hippt::dot(out_direction, primary.hit_info.shading_normal)) / out_pdf);
	out_volume_state = ray_payload.volume_state;

	return true;
}

/**
 * Geometry factor |cos at x3| / squared distance of the segment from 'vertex' to the reconnection vertex x3 of 'sample' (geometric normal of the sample, as
 * the Jacobian of the reconnection shift). 1 for an envmap x3
 */
HIPRT_DEVICE HIPRT_INLINE float ReSTIR_PT_glossy_replay_geometry_factor(const ReSTIRPTReservoirSample& sample, const float3_t& vertex)
{
	if (sample.is_envmap_path())
		return 1.0f;

	float3_t to_vertex	   = vertex - sample.rc_vertex;
	float squared_distance = hippt::dot(to_vertex, to_vertex);
	if (!(squared_distance > 1.0e-12f))
		return 0.0f;

	float cosine = hippt::abs(hippt::dot(sample.rc_vertex_geometric_normal.unpack(), to_vertex)) / sqrtf(squared_distance);

	return cosine / squared_distance;
}

/**
 * True when the geometry factors 'factor' and 'reference_factor' of two versions of a path are within the Jacobian threshold of the reconnection shift reuse
 * (the reconnection Jacobian at x3 between them is their ratio): the shift between them is defined, the same test in both directions
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_glossy_replay_jacobian_valid(const HIPRTRenderData& render_data, float factor, float reference_factor)
{
	if (!(factor > 0.0f) || !(reference_factor > 0.0f))
		return false;

	float threshold = render_data.render_settings.restir_pt_settings.get_jacobian_heuristic_threshold();
	float ratio		= factor / reference_factor;

	return ratio <= threshold && ratio >= 1.0f / threshold;
}

/**
 * Part of the path of 'sample' from 'surface' (x2 or x2') on: BSDF * cosine at the surface toward x3, BSDF * cosine at x3 (full precision normals, as the
 * shading of ReSTIR_PT_Shading), radiance arriving at x3. The same evaluation as the shading of a sample at a primary hit, without the UCW
 */
HIPRT_DEVICE ColorRGB32F ReSTIR_PT_glossy_replay_rest_value(const HIPRTRenderData& render_data,
															const ReSTIRPTReservoirSample& sample,
															ReSTIRPTSurface& surface,
															Xorshift32Generator& random_number_generator)
{
	float3_t to_light_direction_visible_point;
	if (sample.is_envmap_path())
		to_light_direction_visible_point = sample.rc_vertex;
	else
		to_light_direction_visible_point = hippt::normalize(sample.rc_vertex - surface.shading_point);

	// A DI sample seen from behind its emitter carries no light (the test of the target function and of the shading)
	if (!sample.is_envmap_path() && sample.di_sample &&
		compute_cosine_term_at_light_source(sample.rc_vertex_geometric_normal.unpack(), -to_light_direction_visible_point) <= 0.0f)
		return ColorRGB32F(0.0f);

	float bsdf_pdf_visible_point;
	BSDFIncidentLightInfo incident_light_info_at_visible_point = sample.incident_light_info_at_visible_point;
	BSDFContext visible_point_context(surface.view_direction, surface.shading_normal, surface.geometric_normal, to_light_direction_visible_point,
									  incident_light_info_at_visible_point, surface.ray_volume_state, false, surface.material, 0.0f);
	ColorRGB32F bsdf_visible_point = bsdf_dispatcher_eval(render_data, visible_point_context, bsdf_pdf_visible_point, random_number_generator);
	if (!(bsdf_pdf_visible_point > 0.0f))
		return ColorRGB32F(0.0f);

	ColorRGB32F visible_point_throughput = bsdf_visible_point * hippt::abs(hippt::dot(to_light_direction_visible_point, surface.shading_normal));

	ColorRGB32F sample_point_throughput = ColorRGB32F(1.0f);

	if (!sample.di_sample)
	{
		float3_t view_direction					 = hippt::normalize(surface.shading_point - sample.rc_vertex);
		float3_t to_light_direction_sample_point = sample.rc_vertex_incident_light_direction;

		HitInfo rc_vertex_hit_info;
		get_surface_normals_at_point(render_data, sample.rc_vertex_primitive_index, sample.rc_vertex,
									 make_float2(sample.rc_vertex_texcoords_u, sample.rc_vertex_texcoords_v), view_direction, rc_vertex_hit_info);

		int rc_vertex_material_index = render_data.buffers.material_indices[sample.rc_vertex_primitive_index];

		RayVolumeState volume_state = surface.ray_volume_state;
		ReSTIR_PT_update_volume_state_for_sample_point(render_data, volume_state, surface.material, sample.incident_light_info_at_visible_point,
													   rc_vertex_material_index);

		DeviceUnpackedPrincipledFullMaterial rc_vertex_material =
			get_intersection_material(render_data, rc_vertex_material_index, make_float2(sample.rc_vertex_texcoords_u, sample.rc_vertex_texcoords_v));

		BSDFIncidentLightInfo incident_light_info_at_sample_point = sample.incident_light_info_at_sample_point;
		BSDFContext sample_point_context(view_direction, rc_vertex_hit_info.shading_normal, rc_vertex_hit_info.geometric_normal,
										 to_light_direction_sample_point, incident_light_info_at_sample_point, volume_state, false, rc_vertex_material, 0.0f);

		float trash_pdf;
		ColorRGB32F bsdf_sample_point = bsdf_dispatcher_eval(render_data, sample_point_context, trash_pdf, random_number_generator);
		sample_point_throughput		  = bsdf_sample_point * hippt::abs(hippt::dot(to_light_direction_sample_point, rc_vertex_hit_info.shading_normal));
	}

	ColorRGB32F rest_value = visible_point_throughput * sample_point_throughput * sample.rc_vertex_incident_radiance;

	// A NaN (degenerate directions) is a zero value
	if (!(rest_value.luminance() > 0.0f))
		return ColorRGB32F(0.0f);

	return rest_value;
}

/**
 * True when the segment from 'vertex' (primitive 'vertex_primitive_index') to the reconnection vertex x3 of 'sample' is not occluded, with the alpha test
 * decisions of the sample (as the visibility rays of the reconnection shift reuse)
 */
HIPRT_DEVICE bool ReSTIR_PT_glossy_replay_visible(const HIPRTRenderData& render_data,
												  const ReSTIRPTReservoirSample& sample,
												  const float3_t& vertex,
												  int vertex_primitive_index)
{
	float3_t direction;
	float distance;
	if (sample.is_envmap_path())
	{
		direction = sample.rc_vertex;
		distance  = 1.0e35f;
	}
	else
	{
		direction = sample.rc_vertex - vertex;
		distance  = hippt::length(direction);
		if (!(distance > 1.0e-6f))
			return false;

		direction /= distance;
	}

	hiprtRay visibility_ray;
	visibility_ray.origin	 = vertex;
	visibility_ray.direction = direction;

	Xorshift32Generator random_number_generator_alpha_test(sample.visible_to_sample_point_alpha_test_random_seed);

	return !evaluate_shadow_ray_occluded(render_data, visibility_ray, distance, vertex_primitive_index, random_number_generator_alpha_test);
}

/**
 * Integrand k of the shift of the glossy sample 'input' at the primary hit of the glossy pixel 'pixel_index' (not the pixel of the sample): replay of the
 * BSDF sample of x1, traced ray to x2', reconnection to x3 with its visibility. 'out_geometry' is the geometry factor G(x2', x3) (0 when the shift is not
 * defined)
 */
HIPRT_DEVICE ColorRGB32F ReSTIR_PT_glossy_replay_evaluate(const HIPRTRenderData& render_data,
														  const ReSTIRPTGlossyReplayInput& input,
														  unsigned int pixel_index,
														  float& out_geometry)
{
	out_geometry = 0.0f;

	// Volume state wavelength, BSDF evaluations: a generator of the pair, the alpha tests of the replayed ray: a generator of the sample
	Xorshift32Generator random_number_generator(wang_hash(input.bsdf_seed ^ (pixel_index * 0x9E3779B9u)));

	ReSTIRPTGlossyReplayPrimary primary;
	ReSTIR_PT_glossy_replay_load_primary(render_data, pixel_index, primary, random_number_generator);

	float3_t direction;
	ColorRGB32F replay_factor;
	float replay_pdf;
	RayVolumeState volume_state_after_sample;
	if (!ReSTIR_PT_glossy_replay_sample(render_data, primary, input.bsdf_seed, direction, replay_factor, replay_pdf, volume_state_after_sample))
		return ColorRGB32F(0.0f);

	hiprtRay replay_ray;
	replay_ray.origin	 = primary.hit_info.inter_point;
	replay_ray.direction = direction;

	RayPayload ray_payload;
	ray_payload.volume_state = volume_state_after_sample;

	Xorshift32Generator random_number_generator_alpha_test(wang_hash(input.bsdf_seed ^ 0x51ED270Bu));

	HitInfo hit_info;
	if (!trace_main_path_ray(render_data, replay_ray, ray_payload, hit_info, primary.hit_info.primitive_index, random_number_generator_alpha_test))
		return ColorRGB32F(0.0f);

	if (ReSTIR_PT_glossy_replay_smooth_material(ray_payload.material))
		return ColorRGB32F(0.0f);

	ReSTIRPTSurface replayed_surface;
	replayed_surface.material		 = ray_payload.material;
	replayed_surface.primitive_index = hit_info.primitive_index;
	// The volume state of x2' as at a primary hit seen from outside, as the own x2 of the sample (split kernel)
	replayed_surface.ray_volume_state.reconstruct_first_hit(replayed_surface.material, render_data.buffers.material_indices, hit_info.primitive_index,
															random_number_generator);
	replayed_surface.view_direction	  = -direction;
	replayed_surface.shading_normal	  = hit_info.shading_normal;
	replayed_surface.geometric_normal = hit_info.geometric_normal;
	replayed_surface.shading_point	  = hit_info.inter_point;

	float geometry = ReSTIR_PT_glossy_replay_geometry_factor(input.sample, hit_info.inter_point);

	ColorRGB32F rest_value(0.0f);
	if (geometry > 0.0f)
		rest_value = ReSTIR_PT_glossy_replay_rest_value(render_data, input.sample, replayed_surface, random_number_generator);
	if (!(rest_value.luminance() > 0.0f))
		return ColorRGB32F(0.0f);

	if (!ReSTIR_PT_glossy_replay_visible(render_data, input.sample, hit_info.inter_point, hit_info.primitive_index))
		return ColorRGB32F(0.0f);

	ColorRGB32F value = replay_factor * rest_value * geometry;
	if (!(value.luminance() > 0.0f))
		return ColorRGB32F(0.0f);

	out_geometry = geometry;

	return value;
}

/**
 * Mirror point of the pixel of 'primary' for the lobe footprint rule (ReSTIRPTGlossyReplaySettings::footprint_threshold): the hit of the ray from x1 in the
 * mirror direction of the view direction, the peak of the glossy lobe around which the replayed rays of the shift land. Returns false when the ray misses
 * the scene or hits a surface with a perfectly smooth lobe
 */
HIPRT_DEVICE bool ReSTIR_PT_glossy_replay_trace_mirror_point(const HIPRTRenderData& render_data,
															 const ReSTIRPTGlossyReplayPrimary& primary,
															 Xorshift32Generator& random_number_generator,
															 float3_t& out_mirror_point)
{
	hiprtRay mirror_ray;
	mirror_ray.origin	 = primary.hit_info.inter_point;
	mirror_ray.direction = reflect_ray(primary.view_direction, primary.hit_info.shading_normal);

	// A reflection keeps the volume state of the primary hit with the primary material popped from the interior stack, as the BSDF sample of the
	// replayed rays leaves it (ReSTIR_PT_glossy_replay_sample()). A ray that still counts itself inside the primary material skips the boundaries of
	// the materials of lower priority it hits (on some scenes the GPU then never returns from the trace)
	RayPayload ray_payload;
	ray_payload.volume_state = primary.volume_state;
	ray_payload.volume_state.interior_stack.pop(false);

	HitInfo hit_info;
	if (!trace_main_path_ray(render_data, mirror_ray, ray_payload, hit_info, primary.hit_info.primitive_index, random_number_generator))
		return false;

	if (ReSTIR_PT_glossy_replay_smooth_material(ray_payload.material))
		return false;

	out_mirror_point = hit_info.inter_point;

	return true;
}

/**
 * Index of the tile of the pixel (x, y) in the tile lists of the domains (RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE square tiles)
 */
HIPRT_DEVICE HIPRT_INLINE unsigned int ReSTIR_PT_glossy_replay_tile_index(const HIPRTRenderData& render_data, int x, int y)
{
	int tile_count_x = (render_data.render_settings.render_resolution.x + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;

	return static_cast<unsigned int>((y / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE) * tile_count_x + x / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE);
}

/**
 * Reuse domain of a receiver: the glossy pixels of the (2 T + 1)^2 tiles around the tile of the receiver (clipped to the image), without the receiver.
 * The pixels of the other classes are not techniques of the glossy class (their glossy integrand is zero). The tiles hold the lists of their glossy
 * pixels and of their pixels with a shiftable glossy sample (the donors), written by the build lists kernel
 */
struct ReSTIRPTGlossyReplayDomain
{
	int tile_count = 0;
	unsigned int tiles[RESTIR_PT_GLOSSY_REPLAY_MAX_DOMAIN_TILES];
	unsigned int glossy_counts[RESTIR_PT_GLOSSY_REPLAY_MAX_DOMAIN_TILES];
	unsigned int donor_counts[RESTIR_PT_GLOSSY_REPLAY_MAX_DOMAIN_TILES];
	// Glossy pixels and donors of the tiles, the receiver included
	unsigned int glossy_total = 0;
	unsigned int donor_total  = 0;
};

HIPRT_DEVICE HIPRT_INLINE void ReSTIR_PT_glossy_replay_domain_tile_range(
	const HIPRTRenderData& render_data, int x, int y, int& min_tile_x, int& min_tile_y, int& max_tile_x, int& max_tile_y)
{
	int radius = hippt::clamp(0, RESTIR_PT_GLOSSY_REPLAY_MAX_TILE_RADIUS, render_data.render_settings.restir_pt_settings.glossy_replay.tile_radius);

	int tile_count_x = (render_data.render_settings.render_resolution.x + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;
	int tile_count_y = (render_data.render_settings.render_resolution.y + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;

	int tile_x = x / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;
	int tile_y = y / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;

	min_tile_x = hippt::max(0, tile_x - radius);
	min_tile_y = hippt::max(0, tile_y - radius);
	max_tile_x = hippt::min(tile_count_x - 1, tile_x + radius);
	max_tile_y = hippt::min(tile_count_y - 1, tile_y + radius);
}

HIPRT_DEVICE HIPRT_INLINE ReSTIRPTGlossyReplayDomain ReSTIR_PT_glossy_replay_domain(const HIPRTRenderData& render_data, int x, int y)
{
	const ReSTIRPTGlossyReplaySettings& glossy_replay = render_data.render_settings.restir_pt_settings.glossy_replay;

	int min_tile_x, min_tile_y, max_tile_x, max_tile_y;
	ReSTIR_PT_glossy_replay_domain_tile_range(render_data, x, y, min_tile_x, min_tile_y, max_tile_x, max_tile_y);

	int tile_count_x = (render_data.render_settings.render_resolution.x + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;

	ReSTIRPTGlossyReplayDomain domain;
	for (int tile_y = min_tile_y; tile_y <= max_tile_y; tile_y++)
	{
		for (int tile_x = min_tile_x; tile_x <= max_tile_x; tile_x++)
		{
			unsigned int tile_index = static_cast<unsigned int>(tile_y * tile_count_x + tile_x);

			domain.tiles[domain.tile_count]			= tile_index;
			domain.glossy_counts[domain.tile_count] = glossy_replay.tile_glossy_counts[tile_index];
			domain.donor_counts[domain.tile_count]	= glossy_replay.tile_donor_counts[tile_index];

			domain.glossy_total += domain.glossy_counts[domain.tile_count];
			domain.donor_total += domain.donor_counts[domain.tile_count];
			domain.tile_count++;
		}
	}

	return domain;
}

/**
 * Number of glossy pixels of the tiles of the domain of the receiver (x, y), the receiver included: the domain has one pixel less
 */
HIPRT_DEVICE HIPRT_INLINE unsigned int ReSTIR_PT_glossy_replay_domain_glossy_total(const HIPRTRenderData& render_data, int x, int y)
{
	int min_tile_x, min_tile_y, max_tile_x, max_tile_y;
	ReSTIR_PT_glossy_replay_domain_tile_range(render_data, x, y, min_tile_x, min_tile_y, max_tile_x, max_tile_y);

	int tile_count_x = (render_data.render_settings.render_resolution.x + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;

	unsigned int glossy_total = 0;
	for (int tile_y = min_tile_y; tile_y <= max_tile_y; tile_y++)
		for (int tile_x = min_tile_x; tile_x <= max_tile_x; tile_x++)
			glossy_total += render_data.render_settings.restir_pt_settings.glossy_replay.tile_glossy_counts[tile_y * tile_count_x + tile_x];

	return glossy_total;
}

/**
 * A pixel drawn uniformly among the 'total' pixels of the lists 'lists' (counts 'counts') of the tiles of the domain, without 'receiver_pixel_index'
 * (rejection: uniform over the lists without the receiver). 0xFFFFFFFF when the lists hold no other pixel
 */
HIPRT_DEVICE HIPRT_INLINE unsigned int ReSTIR_PT_glossy_replay_draw_from_lists(const ReSTIRPTGlossyReplayDomain& domain,
																			   const unsigned int* counts,
																			   unsigned int total,
																			   const unsigned int* lists,
																			   unsigned int receiver_pixel_index,
																			   Xorshift32Generator& random_number_generator)
{
	for (int attempt = 0; attempt < 64 && total > 0; attempt++)
	{
		unsigned int draw = hippt::min(total - 1, static_cast<unsigned int>(random_number_generator() * total));

		for (int tile = 0; tile < domain.tile_count; tile++)
		{
			if (draw < counts[tile])
			{
				unsigned int pixel_index = lists[domain.tiles[tile] * RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS + draw];
				if (pixel_index != receiver_pixel_index)
					return pixel_index;

				break;
			}

			draw -= counts[tile];
		}
	}

	return 0xFFFFFFFFu;
}

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_H

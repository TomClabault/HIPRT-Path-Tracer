/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_MULTI_SAMPLE_OUTPUT_H
#define DEVICE_RESTIR_PT_MULTI_SAMPLE_OUTPUT_H

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"

// The whole multi-sample output, its includes too, is only compiled with the ReSTIR_PT_MultiSampleOutput kernel option
#if ReSTIR_PT_MultiSampleOutput == KERNEL_OPTION_TRUE

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/Intersect.h"
#include "Device/includes/LightSampling/PDFConversion.h"
#include "Device/includes/Material.h"
#include "Device/includes/ReSTIR/PT/GlossyReplayPosterior.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"
#include "Device/includes/ReSTIR/PT/SpatialTargetFunctionBSDFApproximation.h"
#include "Device/includes/ReSTIR/PT/Utils.h"

#include "HostDeviceCommon/RenderData.h"

/**
 * Multi-sample output of the union domain reuse of ReSTIR PT (ReSTIRPTMultiSampleOutputSettings, ReSTIR_PT_MultiSampleOutput kernel option).
 *
 * The final step of the reuse of a pixel resamples ONE sample among its candidates y_s (the samples of the chosen neighbors shifted to the pixel and the
 * canonical sample), with the resampling weights w_s = m_s(y_s) p_hat(y_s) W_s |J_s| (m_s: MIS weight, with the 1 / (N P) of the stochastic neighbor
 * selection for a neighbor; p_hat: resampling target function at the pixel; W_s: the UCW of the candidate's reservoir; J_s: the Jacobian of its shift).
 * The pixel's estimate is then f(Y) W_Y with Y the selected candidate and W_Y = (sum of the w_s) / p_hat(Y).
 *
 * Its expectation over the final resampling alone (the candidates and their weights fixed) is
 *
 *		E[f(Y) W_Y | candidates] = sum over s of (w_s / sum w) x f(y_s) (sum w) / p_hat(y_s) = sum over s of (w_s / p_hat(y_s)) f(y_s)
 *
 * The multi-sample output evaluates that sum: it is the conditional expectation of an unbiased estimator, so it is unbiased too, and its variance is
 * never larger (Rao-Blackwell). Nothing else changes: the same candidates, the same MIS weights (a partition of unity in expectation, see
 * SpatialGroupwiseMISWeight.h), the same visibility (a chosen neighbor's sample is visible at the pixel: stage 2 of the neighbor selection traced it; the
 * canonical sample is the pixel's own path). The coefficient of a candidate, w_s / p_hat(y_s) = m_s(y_s) W_s |J_s|, is written by the resolve kernel of the
 * pass, and the shading evaluates f(y_s) for every candidate with the full BSDFs, as it evaluates the selected sample of the single output.
 *
 * Cost: one full evaluation of the path contribution per candidate (BSDF at the visible point, material and BSDF at the reconnection vertex) instead of
 * one per pixel, no ray. The output reservoir of the pass is still written.
 *
 * The pixels that the prepare kernel finishes (no primary hit, no domain) have no candidate list: their output reservoir is their estimate
 * (RESTIR_PT_MULTI_SAMPLE_OUTPUT_FALLBACK_BIT).
 *
 * With the delta replay shift (DeltaReplay.h), the passes of the levels output their candidates too, evaluated at the mirror points of the pixels
 */

/**
 * True when the pass that the render data is set up for (ReSTIRPTDeltaReplaySettings::current_level) writes its candidates
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_multi_sample_output_writes_candidates(const HIPRTRenderData& render_data)
{
	return render_data.render_settings.restir_pt_settings.multi_sample_output
			   .candidate_masks[render_data.render_settings.restir_pt_settings.delta_replay.current_level] != nullptr;
}

/**
 * True when the shading uses the candidates of the pass 'pass' (0: the pass of the reconnection shift, k: the pass of level k of the delta replay shift)
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_multi_sample_output_shades_pass(const HIPRTRenderData& render_data, int pass)
{
	return render_data.render_settings.restir_pt_settings.multi_sample_output.candidate_masks[pass] != nullptr;
}

/**
 * The visible point at which the multi-sample output evaluates the candidates: a primary hit or a mirror point of the delta replay shift. References to the
 * shading kernel's own material and volume state: a copy of the material per pixel would be kept in scratch memory
 */
struct ReSTIRPTMultiSampleOutputVisiblePoint
{
	HIPRT_DEVICE ReSTIRPTMultiSampleOutputVisiblePoint(DeviceUnpackedPrincipledFullMaterial& material_,
													   const RayVolumeState& volume_state_,
													   const float3_t& view_direction_,
													   const float3_t& shading_normal_,
													   const float3_t& geometric_normal_,
													   const float3_t& shading_point_)
		: material(material_), volume_state(volume_state_), view_direction(view_direction_), shading_normal(shading_normal_),
		  geometric_normal(geometric_normal_), shading_point(shading_point_)
	{
	}

	DeviceUnpackedPrincipledFullMaterial& material;
	const RayVolumeState& volume_state;
	const float3_t& view_direction;
	const float3_t& shading_normal;
	const float3_t& geometric_normal;
	const float3_t& shading_point;
};

/**
 * Path contribution f(y) of the reservoir sample 'sample' at the visible point 'surface', without its UCW and without the emission of the visible point.
 * The same evaluation as the shading of the selected sample in ReSTIR_PT_Shading: BSDF at the visible point with the sample's lobe information, volume
 * state updated for the reconnection vertex, full precision normals at the reconnection vertex, the backfacing light test of a DI sample.
 *
 * Forced inline, as the function that calls it: out of line, the sample and the visible point passed by reference would live in scratch memory
 */
HIPRT_DEVICE HIPRT_FORCEINLINE ColorRGB32F ReSTIR_PT_multi_sample_output_sample_contribution(const HIPRTRenderData& render_data,
																							 const ReSTIRPTReservoirSample& sample,
																							 const ReSTIRPTMultiSampleOutputVisiblePoint& surface,
																							 Xorshift32Generator& random_number_generator)
{
	if (sample.di_sample && !render_data.render_settings.enable_direct_lighting)
		return ColorRGB32F(0.0f);

	float3_t to_light_direction_visible_point;
	if (sample.is_envmap_path())
		to_light_direction_visible_point = sample.rc_vertex;
	else
		to_light_direction_visible_point = hippt::normalize(sample.rc_vertex - surface.shading_point);

	// The BSDF evaluations take the volume state and the lobe information by reference: copies, the surface is shared by every candidate
	RayVolumeState volume_state								= surface.volume_state;
	BSDFIncidentLightInfo incident_light_info_visible_point = sample.incident_light_info_at_visible_point;

	float bsdf_pdf_visible_point;
	BSDFContext visible_point_context(surface.view_direction, surface.shading_normal, surface.geometric_normal, to_light_direction_visible_point,
									  incident_light_info_visible_point, volume_state, false, surface.material, 0.0f);
	ColorRGB32F bsdf_visible_point = bsdf_dispatcher_eval(render_data, visible_point_context, bsdf_pdf_visible_point, random_number_generator);

	// A zero BSDF PDF at the visible point is a zero contribution (see the NaN note in ReSTIR_PT_Shading)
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

		ReSTIR_PT_update_volume_state_for_sample_point(render_data, volume_state, surface.material, sample.incident_light_info_at_visible_point,
													   rc_vertex_material_index);

		DeviceUnpackedPrincipledFullMaterial rc_vertex_material =
			get_intersection_material(render_data, rc_vertex_material_index, make_float2(sample.rc_vertex_texcoords_u, sample.rc_vertex_texcoords_v));
		BSDFIncidentLightInfo incident_light_info_sample_point = sample.incident_light_info_at_sample_point;
		BSDFContext sample_point_context(view_direction, rc_vertex_hit_info.shading_normal, rc_vertex_hit_info.geometric_normal,
										 to_light_direction_sample_point, incident_light_info_sample_point, volume_state, false, rc_vertex_material, 0.0f);

		float trash_pdf;
		ColorRGB32F bsdf_sample_point = bsdf_dispatcher_eval(render_data, sample_point_context, trash_pdf, random_number_generator);
		sample_point_throughput		  = bsdf_sample_point * hippt::abs(hippt::dot(to_light_direction_sample_point, rc_vertex_hit_info.shading_normal));
	}

	bool backfacing_light = !sample.is_envmap_path() && sample.di_sample &&
							compute_cosine_term_at_light_source(sample.rc_vertex_geometric_normal.unpack(), -to_light_direction_visible_point) <= 0.0f;
	if (backfacing_light)
		return ColorRGB32F(0.0f);

	return visible_point_throughput * sample_point_throughput * sample.rc_vertex_incident_radiance;
}

/**
 * Multi-sample estimate of the pass 'pass' at the pixel 'pixel_index' evaluated at the visible point 'surface': the sum over the candidates of the pixel of
 * their coefficient times their path contribution. 'input_reservoirs' are the input reservoirs of the pass (the candidates' samples). Returns false, without
 * writing 'out_radiance', when the pixel has no candidate list (finished by the prepare kernel): its output reservoir is then its estimate
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_multi_sample_output_shade(const HIPRTRenderData& render_data,
																		int pass,
																		const ReSTIRPTReservoir* input_reservoirs,
																		const ReSTIRPTMultiSampleOutputVisiblePoint& surface,
																		unsigned int pixel_index,
																		Xorshift32Generator& random_number_generator,
																		ColorRGB32F& out_radiance)
{
	const ReSTIRPTMultiSampleOutputSettings& multi_sample_output = render_data.render_settings.restir_pt_settings.multi_sample_output;
	unsigned int pixel_count									 = multi_sample_output.pixel_count;

	unsigned int candidate_mask = multi_sample_output.candidate_masks[pass][pixel_index];
	if (candidate_mask & RESTIR_PT_MULTI_SAMPLE_OUTPUT_FALLBACK_BIT)
		return false;

#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
	// Glossy replay shift: at a glossy pixel, the pass of the reconnection shift estimates the rough lobe class of the paths of the BSDF type, whose
	// integrand is the path contribution times the exact rough lobe posterior of the pixel (GlossyReplay.h), the factor that the shading of the selected
	// sample applies. The UCWs of the rough class samples are divided by their own posterior: shaded without the factor, the pass would estimate the whole
	// integral at the pixel and the glossy class that the shift adds would be counted twice
	bool rough_class_pixel = pass == 0 && ReSTIR_PT_glossy_replay_enabled(render_data) && ReSTIR_PT_glossy_replay_glossy_pixel(render_data, pixel_index);
#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

	ColorRGB32F radiance(0.0f);

	while (candidate_mask != 0)
	{
		unsigned int slot = hippt::lowest_set_bit(candidate_mask);
		candidate_mask &= candidate_mask - 1u;

		unsigned int slot_entry_index = slot * pixel_count + pixel_index;
		float coefficient			  = multi_sample_output.candidate_coefficients[pass][slot_entry_index];
		if (!(coefficient > 0.0f))
			continue;

		ReSTIRPTReservoirSample sample;
		if (slot == RESTIR_PT_MULTI_SAMPLE_OUTPUT_CANONICAL_SLOT)
			// The canonical sample at its own pixel: the identity shift, its lobe information is kept
			sample = input_reservoirs[pixel_index].sample;
		else
		{
			// A neighbor's sample is evaluated at the pixel without delta peak, as its resampling target function was (and as the resolve kernel stores the
			// selected one)
			sample = input_reservoirs[multi_sample_output.candidate_pixels[pass][slot_entry_index]].sample;
			sample.incident_light_info_at_visible_point =
				ReSTIR_PT_target_function_neighbor_sample_incident_light_info(sample.incident_light_info_at_visible_point);
		}

#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
		ColorRGB32F sample_radiance = ReSTIR_PT_multi_sample_output_sample_contribution(render_data, sample, surface, random_number_generator) * coefficient;
		if (rough_class_pixel && !sample.di_sample && sample_radiance.luminance() > 0.0f)
		{
			float3_t direction = sample.is_envmap_path() ? sample.rc_vertex : hippt::normalize(sample.rc_vertex - surface.shading_point);
			sample_radiance *=
				ReSTIR_PT_glossy_replay_pixel_rough_posterior(render_data, pixel_index, surface.volume_state, direction, random_number_generator);
		}

		radiance += sample_radiance;
#else
		radiance += ReSTIR_PT_multi_sample_output_sample_contribution(render_data, sample, surface, random_number_generator) * coefficient;
#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
	}

	out_radiance = radiance;

	return true;
}

#endif // #if ReSTIR_PT_MultiSampleOutput == KERNEL_OPTION_TRUE

#endif // #ifndef DEVICE_RESTIR_PT_MULTI_SAMPLE_OUTPUT_H

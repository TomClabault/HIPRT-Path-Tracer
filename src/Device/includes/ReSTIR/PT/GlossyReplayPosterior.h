/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_POSTERIOR_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_POSTERIOR_H

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"

// Only compiled with the glossy replay shift, its includes too
#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/GBufferDevice.h"
#include "Device/includes/Material.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"

#include "HostDeviceCommon/RenderData.h"

/**
 * Parts of the glossy replay shift (GlossyReplay.h) that the reconnection shift reuse reads: the switch of the shift, the glossy pixel test, the analytic
 * rough lobe posterior of the pixels with a glossy class (target function BSDF approximation) and the exact one (shading of the rough class, multi-sample
 * output included)
 */

/**
 * True when the glossy replay shift is used for this frame: the host only sets the input pointer when the union domain reuse runs
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_glossy_replay_enabled(const HIPRTRenderData& render_data)
{
	return render_data.render_settings.restir_pt_settings.glossy_replay.inputs != nullptr;
}

/**
 * True when the primary hit of 'pixel_index' has a glossy class (pixel flag written by the prepass of the shift)
 */
HIPRT_DEVICE HIPRT_INLINE bool ReSTIR_PT_glossy_replay_glossy_pixel(const HIPRTRenderData& render_data, unsigned int pixel_index)
{
	return (render_data.g_buffer.shading_normals[pixel_index].get_padding() & RESTIR_PT_GLOSSY_REPLAY_PIXEL_FLAG) != 0;
}

/**
 * Analytic share of the diffuse lobe in the sampling PDF of the specular diffuse family sampler for the direction 'incident_light_direction' at a pixel
 * with the posterior parameters 'parameters': cosine-weighted diffuse PDF against the visible-normal GGX PDF of the specular lobe. It is > 0 exactly where
 * the diffuse lobe can sample the direction (diffuse probability > 0, light direction above the shading normal), as the exact posterior
 */
HIPRT_DEVICE HIPRT_INLINE float ReSTIR_PT_glossy_replay_analytic_rough_posterior(const ReSTIRPTGlossyReplayPixelParameters& parameters,
																				 const float3_t& view_direction,
																				 const float3_t& shading_normal,
																				 const float3_t& incident_light_direction)
{
	float view_cosine  = hippt::dot(view_direction, shading_normal);
	float light_cosine = hippt::dot(incident_light_direction, shading_normal);
	if (!(light_cosine > 0.0f))
		return 0.0f;

	float diffuse_pdf = parameters.diffuse_probability * light_cosine * hippt::M_INV_PI;
	if (!(diffuse_pdf > 0.0f))
		return 0.0f;

	if (!(view_cosine > 0.0f) || !(parameters.specular_probability > 0.0f))
		return 1.0f;

	float3_t half_vector = hippt::normalize(view_direction + incident_light_direction);
	float half_cosine	 = hippt::max(0.0f, hippt::dot(half_vector, shading_normal));

	float alpha_squared = parameters.alpha * parameters.alpha;
	float denominator	= half_cosine * half_cosine * (alpha_squared - 1.0f) + 1.0f;
	float distribution	= alpha_squared / (hippt::M_Pi * denominator * denominator);

	float view_masking = 2.0f * view_cosine / (view_cosine + sqrtf(alpha_squared + (1.0f - alpha_squared) * view_cosine * view_cosine));
	float specular_pdf = parameters.specular_probability * distribution * view_masking / (4.0f * view_cosine);

	return diffuse_pdf / (diffuse_pdf + specular_pdf);
}

// The material of the glossy pixels: the specular diffuse material family that shades their primary hit in the initial candidates
using ReSTIRPTGlossyReplayMaterial = DevicePrincipledSpecularDiffuseMaterial;

/**
 * Exact rough lobe posterior of the specular diffuse family 'material' at a primary hit for 'direction': the diffuse part of the sampling PDF of the family
 * sampler over its whole PDF (both from internal_eval_glossy_base(), the evaluation of principled_specialized_specular_diffuse_eval())
 */
HIPRT_DEVICE float ReSTIR_PT_glossy_replay_exact_rough_posterior(const HIPRTRenderData& render_data,
																 ReSTIRPTGlossyReplayMaterial& material,
																 const RayVolumeState& volume_state,
																 const float3_t& view_direction,
																 const float3_t& shading_normal,
																 const float3_t& geometric_normal,
																 const float3_t& direction,
																 Xorshift32Generator& random_number_generator)
{
	RayVolumeState evaluation_volume_state	  = volume_state;
	BSDFIncidentLightInfo incident_light_info = BSDFIncidentLightInfo::NO_INFO;
	BSDFContextT<ReSTIRPTGlossyReplayMaterial> bsdf_context(view_direction, shading_normal, geometric_normal, direction, incident_light_info,
															evaluation_volume_state, false, material, 0.0f);

	float3_t tangent, bitangent;
	build_ONB(bsdf_context.shading_normal, tangent, bitangent);

	float3_t local_view_direction	  = world_to_local_frame(tangent, bitangent, bsdf_context.shading_normal, bsdf_context.view_direction);
	float3_t local_to_light_direction = world_to_local_frame(tangent, bitangent, bsdf_context.shading_normal, bsdf_context.to_light_direction);
	float3_t local_half_vector		  = hippt::normalize(local_view_direction + local_to_light_direction);

	float3_t rotated_tangent, rotated_bitangent;
	build_rotated_ONB(bsdf_context.shading_normal, rotated_tangent, rotated_bitangent, bsdf_context.material.anisotropy_rotation * hippt::M_Pi);

	float3_t local_view_direction_rotated = world_to_local_frame(rotated_tangent, rotated_bitangent, bsdf_context.shading_normal, bsdf_context.view_direction);
	float3_t local_to_light_direction_rotated =
		world_to_local_frame(rotated_tangent, rotated_bitangent, bsdf_context.shading_normal, bsdf_context.to_light_direction);
	float3_t local_half_vector_rotated = hippt::normalize(local_view_direction_rotated + local_to_light_direction_rotated);

	float incident_medium_ior = principled_get_incident_medium_ior(render_data, bsdf_context.volume_state);

	float specular_weight;
	float diffuse_weight;
	principled_specular_diffuse_lobe_weights(bsdf_context.material, !bsdf_context.volume_state.inside_material, specular_weight, diffuse_weight);

	float specular_probability, diffuse_probability;
	principled_specular_diffuse_sampling_probabilities(render_data, bsdf_context.material, local_view_direction.z, bsdf_context.volume_state, specular_weight,
													   diffuse_weight, specular_probability, diffuse_probability);

	float total_pdf = 0.0f;
	ColorRGB32F layers_throughput(1.0f);
	internal_eval_glossy_base(render_data, bsdf_context, local_view_direction, local_to_light_direction, local_half_vector, local_view_direction_rotated,
							  local_to_light_direction_rotated, local_half_vector_rotated, bsdf_context.shading_normal, incident_medium_ior, diffuse_weight,
							  specular_weight, false, diffuse_probability, specular_probability, layers_throughput, total_pdf, random_number_generator);

	float diffuse_pdf = 0.0f;
	ColorRGB32F diffuse_layers_throughput(1.0f);
	internal_eval_glossy_base(render_data, bsdf_context, local_view_direction, local_to_light_direction, local_half_vector, local_view_direction_rotated,
							  local_to_light_direction_rotated, local_half_vector_rotated, bsdf_context.shading_normal, incident_medium_ior, diffuse_weight,
							  specular_weight, false, diffuse_probability, 0.0f, diffuse_layers_throughput, diffuse_pdf, random_number_generator);

	if (!(total_pdf > 0.0f))
		return 0.0f;

	return hippt::clamp(0.0f, 1.0f, diffuse_pdf / total_pdf);
}

/**
 * Exact rough lobe posterior at the primary hit of the glossy pixel 'pixel_index' for 'direction' (volume state of the primary hit given)
 */
HIPRT_DEVICE float ReSTIR_PT_glossy_replay_pixel_rough_posterior(const HIPRTRenderData& render_data,
																 unsigned int pixel_index,
																 const RayVolumeState& volume_state,
																 const float3_t& direction,
																 Xorshift32Generator& random_number_generator)
{
	ReSTIRPTGlossyReplayMaterial material;
	load_effective_material(render_data.g_buffer.materials[pixel_index], material);

	float3_t view_direction	  = render_data.g_buffer.get_view_direction(render_data.current_camera.position, pixel_index);
	float3_t shading_normal	  = render_data.g_buffer.shading_normals[pixel_index].unpack();
	float3_t geometric_normal = render_data.g_buffer.geometric_normals[pixel_index].unpack();

	return ReSTIR_PT_glossy_replay_exact_rough_posterior(render_data, material, volume_state, view_direction, shading_normal, geometric_normal, direction,
														 random_number_generator);
}

/**
 * Factor of the target function BSDF approximation of the reconnection shift reuse at the pixel 'pixel_index' for 'sample': at a pixel with a glossy class,
 * that reuse estimates the rough lobe class of the paths of the BSDF type (not DI samples), whose integrand is the path contribution times the rough lobe
 * posterior. The approximation takes the analytic posterior, positive exactly where the exact one is: the MIS weights of the reuse stay a partition
 * of unity. 1 everywhere else (other pixels, DI samples, shift not used, the passes of the delta levels whose G-buffers have no glossy flag)
 */
HIPRT_DEVICE HIPRT_INLINE float ReSTIR_PT_glossy_replay_approximation_rough_factor(const HIPRTRenderData& render_data,
																				   const ReSTIRPTReservoirSample& sample,
																				   int pixel_index,
																				   unsigned int pixel_flags,
																				   const float3_t& shading_point,
																				   const float3_t& shading_normal,
																				   const float3_t& incident_light_direction)
{
	if ((pixel_flags & RESTIR_PT_GLOSSY_REPLAY_PIXEL_FLAG) == 0 || sample.di_sample || !ReSTIR_PT_glossy_replay_enabled(render_data))
		return 1.0f;

	// Only the pixels of the primary G-buffer have a glossy class: they are seen from the camera
	float3_t view_direction = hippt::normalize(render_data.current_camera.position - shading_point);

	return ReSTIR_PT_glossy_replay_analytic_rough_posterior(render_data.render_settings.restir_pt_settings.glossy_replay.pixel_parameters[pixel_index],
															view_direction, shading_normal, incident_light_direction);
}

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_POSTERIOR_H

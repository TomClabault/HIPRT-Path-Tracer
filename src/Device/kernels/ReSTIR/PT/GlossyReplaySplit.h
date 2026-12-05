/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_SPLIT_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_SPLIT_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Hash.h"
#include "Device/includes/ReSTIR/PT/GlossyReplay.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Splits the initial candidates reservoirs of the glossy pixels by lobe class (GlossyReplay.h), after the prepass and before the delta replay split and
 * the reconnection shift reuse:
 *	- glossy class: the sample leaves the input of the reconnection shift reuse (empty reservoir there) for the glossy input of its pixel, with the data of its
 * own path in the measure of the shift
 *	- rough class, BSDF type (not a DI sample): the UCW of the sample in the input of the reconnection shift reuse is divided by its own rough lobe posterior
 * The glossy input of every pixel is reset first (its flags): the proposals of the selection read it at any pixel.
 *
 * One thread per pixel over 8 x 8 blocks. Traces no ray
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_GlossyReplaySplit()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_GlossyReplaySplit(HIPRTRenderData render_data, int x, int y)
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
	ReSTIRPTReservoir* reconnection_input_reservoirs  = render_data.render_settings.restir_pt_settings.initial_candidates.initial_candidates_buffer;

	glossy_replay.inputs[pixel_index].flags = 0u;

	if (!render_data.aux_buffers.pixel_active[pixel_index] || render_data.g_buffer.first_hit_prim_index[pixel_index] == -1)
		return;

	bool glossy_pixel = ReSTIR_PT_glossy_replay_glossy_pixel(render_data, pixel_index);

	ReSTIRPTReservoir reservoir = reconnection_input_reservoirs[pixel_index];
	if (!(reservoir.UCW > 0.0f))
		return;

	unsigned int sample_class = ReSTIR_PT_delta_replay_sample_classes(render_data)[pixel_index];
	bool glossy_sample		  = sample_class == RESTIR_PT_DELTA_REPLAY_CLASS_GLOSSY;
	bool rough_bsdf_sample	  = sample_class == RESTIR_PT_DELTA_REPLAY_CLASS_CONTINUOUS && glossy_pixel && !reservoir.sample.di_sample;
	if (!glossy_sample && !rough_bsdf_sample)
		// Neither a glossy sample nor a rough class sample of the BSDF type at a glossy pixel (the classes of the delta replay shift are split by its own
		// kernel): the sample is unchanged
		return;

	// Volume state and BSDF evaluations of the primary hit: their own generator, the seed chain of the pixel is not touched
	Xorshift32Generator random_number_generator(wang_hash(render_data.get_updated_random_seed(pixel_index) ^ 0x6A09E667u));

	ReSTIRPTGlossyReplayPrimary primary;
	ReSTIR_PT_glossy_replay_load_primary(render_data, pixel_index, primary, random_number_generator);

	if (rough_bsdf_sample)
	{
		// Rough class sample of the BSDF type at a glossy pixel: the UCW of its thinned distribution
		float3_t direction = hippt::normalize(reservoir.sample.rc_vertex - primary.hit_info.inter_point);
		float posterior	   = ReSTIR_PT_glossy_replay_exact_rough_posterior(render_data, primary.material, primary.volume_state, primary.view_direction,
																		   primary.hit_info.shading_normal, primary.hit_info.geometric_normal, direction,
																		   random_number_generator);

		if (posterior > 0.0f)
			reconnection_input_reservoirs[pixel_index].UCW = reservoir.UCW / posterior;
		else
			// The diffuse lobe cannot sample that direction: the integrand of the class is zero there, the sample carries nothing
			reconnection_input_reservoirs[pixel_index] = ReSTIR_PT_delta_replay_empty_reservoir();

		return;
	}

	// Glossy sample: it leaves the input of the reconnection shift reuse
	reconnection_input_reservoirs[pixel_index] = ReSTIR_PT_delta_replay_empty_reservoir();

	// The initial candidates mark glossy samples only at the glossy pixels: a glossy sample always is at a glossy pixel
	if (!glossy_pixel)
		return;

	// The hit of the own glossy BSDF sample (x2), written by the initial candidates of this frame
	ReSTIRPTDeltaReplayOwnHit own_hit = glossy_replay.own_hits[pixel_index];
	if (own_hit.primitive_index < 0)
		return;

	float3_t own_direction = hippt::normalize(own_hit.position - primary.hit_info.inter_point);

	// Replay of the own random numbers: the exact direction of the own BSDF sample (the direction from x1 to the stored hit differs from it by the ray
	// offsets, enough to miss the delta peak of a perfectly smooth x2 near x1) and the volume state after the sample (the stack without the material of
	// x1)
	RayVolumeState volume_state_after_sample = primary.volume_state;
	float3_t replayed_direction;
	ColorRGB32F replayed_factor;
	float replayed_pdf;
	bool replay_valid = ReSTIR_PT_glossy_replay_sample(render_data, primary, glossy_replay.bsdf_seeds[pixel_index], replayed_direction, replayed_factor,
													   replayed_pdf, volume_state_after_sample);
	if (replay_valid && hippt::dot(replayed_direction, own_direction) > 0.999f)
		own_direction = replayed_direction;

	// BSDF * cosine and mixture PDF of the own BSDF sample at x1 (the evaluation the sampler of the initial candidates returns)
	float own_pdf;
	BSDFIncidentLightInfo own_incident_light_info = BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SPECULAR_LOBE;
	RayVolumeState own_evaluation_volume_state	  = primary.volume_state;
	BSDFContextT<ReSTIRPTGlossyReplayMaterial> own_context(primary.view_direction, primary.hit_info.shading_normal, primary.hit_info.geometric_normal,
														   own_direction, own_incident_light_info, own_evaluation_volume_state, false, primary.material, 0.0f);
	ColorRGB32F own_bsdf = bsdf_dispatcher_eval(render_data, own_context, own_pdf, random_number_generator);

	ColorRGB32F own_bsdf_cosine = own_bsdf * hippt::abs(hippt::dot(own_direction, primary.hit_info.shading_normal));

	HitInfo own_hit_info;
	get_surface_normals_at_point(render_data, own_hit.primitive_index, own_hit.position, own_hit.texcoords, -own_direction, own_hit_info);

	ReSTIRPTSurface own_surface;
	own_surface.material		= get_intersection_material(render_data, render_data.buffers.material_indices[own_hit.primitive_index], own_hit.texcoords);
	own_surface.primitive_index = own_hit.primitive_index;
	// The volume state of x2 as at a primary hit seen from outside, the convention of the mirror points of the delta replay shift: a glass x2 refracts
	// with the right media
	own_surface.ray_volume_state.reconstruct_first_hit(own_surface.material, render_data.buffers.material_indices, own_hit.primitive_index,
													   random_number_generator);
	own_surface.view_direction	 = -own_direction;
	own_surface.shading_normal	 = own_hit_info.shading_normal;
	own_surface.geometric_normal = own_hit_info.geometric_normal;
	own_surface.shading_point	 = own_hit.position;

	// A perfectly smooth lobe at x2 or x3: the sample may have taken a delta lobe there, it is only estimated at its own pixel
	bool shiftable = !ReSTIR_PT_glossy_replay_smooth_material(own_surface.material);
	if (shiftable && !reservoir.sample.di_sample && !reservoir.sample.is_envmap_path())
	{
		DeviceUnpackedPrincipledFullMaterial rc_vertex_material =
			get_intersection_material(render_data, render_data.buffers.material_indices[reservoir.sample.rc_vertex_primitive_index],
									  make_float2(reservoir.sample.rc_vertex_texcoords_u, reservoir.sample.rc_vertex_texcoords_v));
		shiftable = !ReSTIR_PT_glossy_replay_smooth_material(rc_vertex_material);
	}

	float geometry		   = ReSTIR_PT_glossy_replay_geometry_factor(reservoir.sample, own_hit.position);
	ColorRGB32F rest_value = ReSTIR_PT_glossy_replay_rest_value(render_data, reservoir.sample, own_surface, random_number_generator);

	ReSTIRPTGlossyReplayInput input;
	input.sample	= reservoir.sample;
	input.bsdf_seed = glossy_replay.bsdf_seeds[pixel_index];
	input.flags		= RESTIR_PT_GLOSSY_REPLAY_INPUT_VALID;

	// The own estimate: the contribution of the path (the shading of ReSTIR_PT_Shading with x2 as the visible point) times the UCW
	input.own_contribution = own_bsdf_cosine * rest_value * reservoir.UCW;

	bool own_value_valid = own_pdf > 0.0f && geometry > 0.0f && rest_value.luminance() > 0.0f && own_bsdf_cosine.luminance() > 0.0f;
	if (own_value_valid)
	{
		ColorRGB32F own_factor = own_bsdf_cosine / own_pdf;

		input.own_geometry = geometry;
		input.own_target   = (own_factor * rest_value).luminance() * geometry;
		input.own_rest	   = (rest_value * geometry).luminance();
		input.area_ucw	   = reservoir.UCW * own_pdf / geometry;

		if (shiftable && input.own_target > 0.0f && input.area_ucw > 0.0f)
			input.flags |= RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE;
	}

	glossy_replay.inputs[pixel_index] = input;

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_SPLIT_H

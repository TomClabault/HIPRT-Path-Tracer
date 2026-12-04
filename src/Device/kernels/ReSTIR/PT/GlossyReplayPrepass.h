/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_PREPASS_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_PREPASS_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Hash.h"
#include "Device/includes/ReSTIR/PT/GlossyReplay.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Glossy pixels of the glossy replay shift (GlossyReplay.h), before the split kernel and the reconnection shift reuse: sets the glossy flag in the pixel flags
 * of the G-buffer and writes the parameters of the analytic rough lobe posterior of the pixel. With the lobe footprint rule
 * (ReSTIRPTGlossyReplaySettings::footprint_rule), it runs before the initial candidates and keeps the glossy flag only at the pixels whose mirror point
 * passes the rule.
 *
 * One thread per pixel over 8 x 8 blocks. Traces no ray without the lobe footprint rule, one mirror ray per pixel of a glossy material with it
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_GlossyReplayPrepass()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_GlossyReplayPrepass(HIPRTRenderData render_data, int x, int y)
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

	if (!render_data.aux_buffers.pixel_active[pixel_index] || render_data.g_buffer.first_hit_prim_index[pixel_index] == -1)
		return;

	if (!ReSTIR_PT_glossy_replay_primary_family_specular_diffuse(render_data, pixel_index))
		return;

	ReSTIRPTGlossyReplayMaterial material;
	load_effective_material(render_data.g_buffer.materials[pixel_index], material);
	if (!ReSTIR_PT_glossy_replay_glossy_material(render_data, material))
		return;

	// The volume state of the primary hit gives the incident medium of the sampling probabilities: its own generator, the seed chain of the pixel is not
	// touched
	Xorshift32Generator random_number_generator(wang_hash(render_data.get_updated_random_seed(pixel_index) ^ 0x3C6EF372u));

	ReSTIRPTGlossyReplayPrimary primary;
	ReSTIR_PT_glossy_replay_load_primary(render_data, pixel_index, primary, random_number_generator);

	float view_cosine = hippt::dot(primary.view_direction, primary.hit_info.shading_normal);

	float specular_weight;
	float diffuse_weight;
	principled_specular_diffuse_lobe_weights(primary.material, !primary.volume_state.inside_material, specular_weight, diffuse_weight);

	ReSTIRPTGlossyReplayPixelParameters parameters;
	principled_specular_diffuse_sampling_probabilities(render_data, primary.material, view_cosine, primary.volume_state, specular_weight, diffuse_weight,
													   parameters.specular_probability, parameters.diffuse_probability);

	float alpha_y;
	MaterialUtils::get_alphas(primary.material.roughness, 0.0f, parameters.alpha, alpha_y);

	render_data.render_settings.restir_pt_settings.glossy_replay.pixel_parameters[pixel_index] = parameters;

	const ReSTIRPTGlossyReplaySettings& glossy_replay = render_data.render_settings.restir_pt_settings.glossy_replay;

	// Lobe footprint rule: no glossy class without a valid mirror point or when the footprint of the glossy lobe on the reflected surface, in pixels of
	// the screen at the depth of the primary hit, reaches the threshold
	if (glossy_replay.footprint_rule)
	{
		float3_t mirror_point;
		if (!ReSTIR_PT_glossy_replay_trace_mirror_point(render_data, primary, random_number_generator, mirror_point))
			return;

		float footprint_radius = 2.0f * parameters.alpha * hippt::length(mirror_point - primary.hit_info.inter_point);
		float pixel_footprint  = hippt::length(primary.hit_info.inter_point - render_data.current_camera.position) * 2.0f *
								tanf(render_data.current_camera.vertical_fov * 0.5f) / render_data.render_settings.render_resolution.y;
		if (footprint_radius >= glossy_replay.footprint_threshold * pixel_footprint)
			return;
	}

	Octahedral24BitNormalPadded32b packed_shading_normal = render_data.g_buffer.shading_normals[pixel_index];
	packed_shading_normal.set_padding(static_cast<unsigned char>(packed_shading_normal.get_padding() | RESTIR_PT_GLOSSY_REPLAY_PIXEL_FLAG));
	render_data.g_buffer.shading_normals[pixel_index] = packed_shading_normal;

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_PREPASS_H

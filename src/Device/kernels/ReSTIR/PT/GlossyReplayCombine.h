/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_COMBINE_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_COMBINE_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/ReSTIR/PT/GlossyReplay.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Estimate of the glossy class of every glossy receiver (GlossyReplay.h), after the evaluate kernel: the canonical term with its group-wise MIS weight
 * from the probes, plus the slot terms with their group-wise MIS weights (donor's own value, center value, companion), written to the output radiance that
 * the shading adds.
 *
 * Every MIS term of a path is taken at the version of the path at that pixel: a term whose geometry factor at x3 leaves the Jacobian threshold of the
 * version at the receiver is zero (the shift between them is not defined, in both directions)
 *
 * One thread per pixel over 8 x 8 blocks. Traces no ray
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_GlossyReplayCombine()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_GlossyReplayCombine(HIPRTRenderData render_data, int x, int y)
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
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);

	const ReSTIRPTGlossyReplaySettings& glossy_replay = render_data.render_settings.restir_pt_settings.glossy_replay;

	if (!render_data.aux_buffers.pixel_active[pixel_index] || render_data.g_buffer.first_hit_prim_index[pixel_index] == -1 ||
		!ReSTIR_PT_glossy_replay_glossy_pixel(render_data, pixel_index))
		return;

	int slot_count	= hippt::clamp(0, RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS, glossy_replay.slot_count);
	int probe_count = hippt::clamp(2, RESTIR_PT_GLOSSY_REPLAY_MAX_PROBES, glossy_replay.probe_count);

	// Pixels of the domain: the glossy pixels of its tiles without this one
	unsigned int domain_glossy_total = ReSTIR_PT_glossy_replay_domain_glossy_total(render_data, static_cast<int>(x), static_cast<int>(y));
	unsigned int domain_pixel_count	 = domain_glossy_total > 0 ? domain_glossy_total - 1 : 0;

	// Group-wise MIS weights with groups of 2 pixels: the sum over the domain of the terms is (|D| / 2) x the sum over a group of 2 uniform pixels
	float group_scale = domain_pixel_count / 2.0f;

	ColorRGB32F radiance(0.0f);

	const ReSTIRPTGlossyReplayInput& own_input = glossy_replay.inputs[pixel_index];
	if ((own_input.flags & RESTIR_PT_GLOSSY_REPLAY_INPUT_VALID) != 0)
	{
		float canonical_weight = 1.0f;

		if ((own_input.flags & RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE) != 0 && domain_pixel_count > 0)
		{
			float probe_targets[RESTIR_PT_GLOSSY_REPLAY_MAX_PROBES];
			for (int probe = 0; probe < probe_count; probe++)
			{
				unsigned int probe_entry_index = (2 * RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS + probe) * pixel_count + pixel_index;

				probe_targets[probe] = glossy_replay.item_pixels[probe_entry_index] >= 0 ? glossy_replay.item_targets[probe_entry_index] : 0.0f;
				if (!ReSTIR_PT_glossy_replay_jacobian_valid(render_data, glossy_replay.item_geometries[probe_entry_index], own_input.own_geometry))
					probe_targets[probe] = 0.0f;
			}

			// U-statistic over every pair of probes, as SpatialGroupwiseMISWeight.h
			float bracket_sum		  = 0.0f;
			unsigned int subset_count = 0;
			for (int first = 0; first < probe_count; first++)
			{
				for (int second = first + 1; second < probe_count; second++)
				{
					float denominator = own_input.own_target + group_scale * (probe_targets[first] + probe_targets[second]);
					bracket_sum += denominator > 0.0f ? own_input.own_target / denominator : 0.0f;
					subset_count++;
				}
			}

			canonical_weight = subset_count > 0 ? bracket_sum / subset_count : 1.0f;
		}

		radiance += own_input.own_contribution * canonical_weight;
	}

	for (int slot = 0; slot < slot_count; slot++)
	{
		unsigned int slot_entry_index = slot * pixel_count + pixel_index;

		float slot_ucw = glossy_replay.slot_ucws[slot_entry_index];
		if (!(slot_ucw > 0.0f))
			continue;

		ColorRGB32F center_value = glossy_replay.slot_values[slot_entry_index];
		float center_target		 = center_value.luminance();
		if (!(center_target > 0.0f))
			continue;

		const ReSTIRPTGlossyReplayInput& donor_input = glossy_replay.inputs[glossy_replay.item_owners[slot_entry_index]];

		// The shift from the donor to this pixel: its Jacobian at x3 is the ratio of the geometry factors
		float center_geometry = glossy_replay.item_geometries[slot_entry_index];
		if (!ReSTIR_PT_glossy_replay_jacobian_valid(render_data, center_geometry, donor_input.own_geometry))
			continue;

		unsigned int companion_entry_index = (RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS + slot) * pixel_count + pixel_index;

		float companion_target = 0.0f;
		if (glossy_replay.item_pixels[companion_entry_index] >= 0 &&
			ReSTIR_PT_glossy_replay_jacobian_valid(render_data, glossy_replay.item_geometries[companion_entry_index], center_geometry))
			companion_target = glossy_replay.item_targets[companion_entry_index];

		float denominator = center_target + group_scale * (donor_input.own_target + companion_target);
		float mis_weight  = denominator > 0.0f ? donor_input.own_target / denominator : 0.0f;

		ColorRGB32F slot_term = center_value * (mis_weight * donor_input.area_ucw * slot_ucw / slot_count);
		if (!(slot_term.luminance() >= 0.0f) || !(slot_term.luminance() < 1.0e30f))
			continue;

		radiance += slot_term;
	}

	glossy_replay.output_radiance[pixel_index] = radiance;

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_COMBINE_H

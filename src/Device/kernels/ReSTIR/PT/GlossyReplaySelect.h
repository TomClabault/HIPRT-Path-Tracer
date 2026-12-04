/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_SELECT_H
#define DEVICE_RESTIR_PT_GLOSSY_REPLAY_SELECT_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Hash.h"
#include "Device/includes/ReSTIR/PT/GlossyReplay.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Neighbor selection of the glossy replay shift (GlossyReplay.h) at every glossy receiver, after the build lists kernel: K proposals drawn uniformly
 * among the donors of the domain, their proxies (replay of the BSDF sample of x1 at the receiver, no ray), the pick of every slot with the defensive share, the
 * uniform companion of every slot and the canonical probes. Writes the work items of the receiver: the items evaluated at the pixel of their sample take its
 * own value here, the items at a pixel without glossy class are zero, the others go to the queue of the evaluate kernel.
 *
 * One thread per pixel over 8 x 8 blocks. Traces no ray
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_GlossyReplaySelect()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_GlossyReplaySelect(HIPRTRenderData render_data, int x, int y)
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

	int slot_count		  = hippt::clamp(0, RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS, glossy_replay.slot_count);
	int probe_count		  = hippt::clamp(2, RESTIR_PT_GLOSSY_REPLAY_MAX_PROBES, glossy_replay.probe_count);
	int proposal_count	  = hippt::clamp(1, RESTIR_PT_GLOSSY_REPLAY_MAX_PROPOSALS, glossy_replay.proposal_count);
	float defensive_share = hippt::clamp(0.0f, 1.0f, glossy_replay.defensive_share);

	// Every item of the receiver starts empty, every slot without pick
	for (int item = 0; item < RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS; item++)
		glossy_replay.item_pixels[item * pixel_count + pixel_index] = -1;

	for (int slot = 0; slot < RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS; slot++)
		glossy_replay.slot_ucws[slot * pixel_count + pixel_index] = 0.0f;

	// The domain: the glossy pixels of the tiles without the receiver (a glossy pixel itself), its donors: the pixels with a shiftable glossy sample
	ReSTIRPTGlossyReplayDomain domain = ReSTIR_PT_glossy_replay_domain(render_data, static_cast<int>(x), static_cast<int>(y));
	if (domain.glossy_total <= 1)
		return;

	bool receiver_donor		 = (glossy_replay.inputs[pixel_index].flags & RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE) != 0;
	unsigned int donor_count = domain.donor_total - (receiver_donor ? 1u : 0u);

	// Draws of the selection: their own generator, the seed chain of the pixel is not touched
	Xorshift32Generator random_number_generator(wang_hash(render_data.get_updated_random_seed(pixel_index) ^ 0xBB67AE85u));

	ReSTIRPTGlossyReplayPrimary primary;
	ReSTIR_PT_glossy_replay_load_primary(render_data, pixel_index, primary, random_number_generator);

	// Proposals and their proxies. A proposal is eligible when its sample is shiftable and the replay of its BSDF sample at this pixel stays in the glossy
	// class: the exact value of the shift can only be > 0 for those
	unsigned int proposal_pixels[RESTIR_PT_GLOSSY_REPLAY_MAX_PROPOSALS];
	float proposal_proxies[RESTIR_PT_GLOSSY_REPLAY_MAX_PROPOSALS];
	bool proposal_eligible[RESTIR_PT_GLOSSY_REPLAY_MAX_PROPOSALS];

	float proxy_sum	   = 0.0f;
	int eligible_count = 0;

	for (int proposal = 0; proposal < proposal_count; proposal++)
	{
		unsigned int proposal_pixel_index = 0xFFFFFFFFu;
		if (donor_count > 0)
			proposal_pixel_index = ReSTIR_PT_glossy_replay_draw_from_lists(domain, domain.donor_counts, domain.donor_total, glossy_replay.tile_donor_lists,
																		   pixel_index, random_number_generator);

		proposal_pixels[proposal]	= proposal_pixel_index;
		proposal_proxies[proposal]	= 0.0f;
		proposal_eligible[proposal] = false;

		if (proposal_pixel_index == 0xFFFFFFFFu)
			continue;

		const ReSTIRPTGlossyReplayInput& proposal_input = glossy_replay.inputs[proposal_pixel_index];
		if ((proposal_input.flags & RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE) == 0)
			continue;

		float3_t replayed_direction;
		ColorRGB32F replay_factor;
		float replay_pdf;
		RayVolumeState volume_state_after_sample;
		if (!ReSTIR_PT_glossy_replay_sample(render_data, primary, proposal_input.bsdf_seed, replayed_direction, replay_factor, replay_pdf,
											volume_state_after_sample))
			continue;

		float proxy = replay_factor.luminance() * proposal_input.own_rest * proposal_input.area_ucw;

		proposal_eligible[proposal] = true;
		proposal_proxies[proposal]	= proxy > 0.0f && proxy < 1.0e30f ? proxy : 0.0f;
		proxy_sum += proposal_proxies[proposal];
		eligible_count++;
	}

	// Pick probability of an eligible proposal: (1 - a) proxy / sum + a / eligible count, the whole pick on the uniform part without proxy
	float proxy_share	= proxy_sum > 0.0f ? 1.0f - defensive_share : 0.0f;
	float uniform_share = 1.0f - proxy_share;

	unsigned int queued_items[RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS];
	int queued_count = 0;

	if (eligible_count > 0)
	{
		for (int slot = 0; slot < slot_count; slot++)
		{
			float pick_random = random_number_generator();

			int picked					 = -1;
			float pick_probability		 = 0.0f;
			float cumulative_probability = 0.0f;
			for (int proposal = 0; proposal < proposal_count; proposal++)
			{
				if (!proposal_eligible[proposal])
					continue;

				float probability = uniform_share / eligible_count;
				if (proxy_share > 0.0f)
					probability += proxy_share * proposal_proxies[proposal] / proxy_sum;

				cumulative_probability += probability;
				picked			 = proposal;
				pick_probability = probability;
				if (pick_random < cumulative_probability)
					break;
			}

			// The companion of the slot, uniform in the domain, independent of the pick
			unsigned int companion_pixel_index = ReSTIR_PT_glossy_replay_draw_from_lists(domain, domain.glossy_counts, domain.glossy_total,
																						 glossy_replay.tile_glossy_lists, pixel_index, random_number_generator);

			if (picked < 0 || !(pick_probability > 0.0f))
				continue;

			unsigned int donor_pixel_index = proposal_pixels[picked];

			// The uniform proposals estimate the sum over the donors of the domain
			glossy_replay.slot_ucws[slot * pixel_count + pixel_index] = donor_count / (proposal_count * pick_probability);

			// The center item: the sample of the donor at this pixel
			int center_item													   = slot;
			glossy_replay.item_pixels[center_item * pixel_count + pixel_index] = static_cast<int>(pixel_index);
			glossy_replay.item_owners[center_item * pixel_count + pixel_index] = static_cast<int>(donor_pixel_index);
			queued_items[queued_count++]									   = pixel_index * RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS + center_item;

			// The companion item: the sample of the donor at the companion
			int companion_item = RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS + slot;
			if (companion_pixel_index == 0xFFFFFFFFu)
				// No other pixel in the domain (never with a donor in it): no companion term
				continue;

			glossy_replay.item_pixels[companion_item * pixel_count + pixel_index] = static_cast<int>(companion_pixel_index);
			glossy_replay.item_owners[companion_item * pixel_count + pixel_index] = static_cast<int>(donor_pixel_index);

			if (companion_pixel_index == donor_pixel_index)
			{
				// At the pixel of the sample: its own value
				glossy_replay.item_targets[companion_item * pixel_count + pixel_index]	  = glossy_replay.inputs[donor_pixel_index].own_target;
				glossy_replay.item_geometries[companion_item * pixel_count + pixel_index] = glossy_replay.inputs[donor_pixel_index].own_geometry;
			}
			else if (!ReSTIR_PT_glossy_replay_glossy_pixel(render_data, companion_pixel_index))
			{
				// No glossy class at the companion: it cannot produce the path
				glossy_replay.item_targets[companion_item * pixel_count + pixel_index]	  = 0.0f;
				glossy_replay.item_geometries[companion_item * pixel_count + pixel_index] = 0.0f;
			}
			else
				queued_items[queued_count++] = pixel_index * RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS + companion_item;
		}
	}

	// Canonical probes: only for a shiftable own sample (an unshiftable one has the MIS weight 1)
	const ReSTIRPTGlossyReplayInput& own_input = glossy_replay.inputs[pixel_index];
	if ((own_input.flags & RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE) != 0)
	{
		for (int probe = 0; probe < probe_count; probe++)
		{
			unsigned int probe_pixel_index = ReSTIR_PT_glossy_replay_draw_from_lists(domain, domain.glossy_counts, domain.glossy_total,
																					 glossy_replay.tile_glossy_lists, pixel_index, random_number_generator);
			if (probe_pixel_index == 0xFFFFFFFFu)
				continue;

			int probe_item													  = 2 * RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS + probe;
			glossy_replay.item_pixels[probe_item * pixel_count + pixel_index] = static_cast<int>(probe_pixel_index);
			glossy_replay.item_owners[probe_item * pixel_count + pixel_index] = static_cast<int>(pixel_index);

			if (!ReSTIR_PT_glossy_replay_glossy_pixel(render_data, probe_pixel_index))
			{
				glossy_replay.item_targets[probe_item * pixel_count + pixel_index]	  = 0.0f;
				glossy_replay.item_geometries[probe_item * pixel_count + pixel_index] = 0.0f;
			}
			else
				queued_items[queued_count++] = pixel_index * RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS + probe_item;
		}
	}

	if (queued_count == 0)
		return;

	unsigned int queue_offset = hippt::atomic_fetch_add(glossy_replay.queue_size, static_cast<unsigned int>(queued_count));
	for (int queued = 0; queued < queued_count; queued++)
		glossy_replay.queue[queue_offset + queued] = queued_items[queued];

#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
}

#endif // #ifndef DEVICE_RESTIR_PT_GLOSSY_REPLAY_SELECT_H

/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_NEIGHBOR_BUDGET_SWITCH_MEASURE_H
#define DEVICE_RESTIR_PT_NEIGHBOR_BUDGET_SWITCH_MEASURE_H

#include "Device/includes/FixIntellisense.h"

#include "HostDeviceCommon/RenderData.h"

/**
 * Luminance of the radiance of a pixel in the frame launched last, 0 for a non-finite value: the shading does not write the pixels that fail its
 * sanity check, whose radiance buffer then holds a value of an older frame or of no frame at all
 */
HIPRT_DEVICE HIPRT_INLINE float ReSTIR_PT_neighbor_budget_switch_luminance(const ColorRGB32F& radiance)
{
	float luminance = radiance.luminance();

	return hippt::is_finite(luminance) ? luminance : 0.0f;
}

/**
 * Measurement of the automatic switch of the neighbor budget of the union domain reuse (ReSTIRPTSPMISUnionDomainSettings::
 * budget_switch_maximum_near_black_share), on the radiance of the frame launched last, the first frame after a reset:
 *	- counter 0: the lit pixels, whose mean luminance over the box of radius RESTIR_PT_SPMIS_UNION_DOMAIN_BUDGET_SWITCH_BOX_RADIUS around them (edge
 *	  pixels repeated outside the image) is above 1.0e-6
 *	- counter 1: the lit pixels whose luminance is below RESTIR_PT_SPMIS_UNION_DOMAIN_BUDGET_SWITCH_NEAR_BLACK_FRACTION x their box mean
 *
 * One thread per pixel over 8 x 8 blocks, once per reset. Traces no ray
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_RENDER_DATA[sizeof(HIPRTRenderData)];
}
GLOBAL_KERNEL_SIGNATURE(void) __launch_bounds__(64) ReSTIR_PT_NeighborBudgetSwitchMeasure()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_NeighborBudgetSwitchMeasure(HIPRTRenderData render_data, int x, int y)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_RENDER_DATA);

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
#endif
	int width  = render_data.render_settings.render_resolution.x;
	int height = render_data.render_settings.render_resolution.y;
	if (x >= width || y >= height)
		return;

	unsigned int* counters = render_data.render_settings.restir_pt_settings.spmis_settings.union_domain.budget_switch_counters;
	if (counters == nullptr)
		return;

	const ColorRGB32F* radiance = render_data.buffers.last_frame_ray_colors;
	int radius					= RESTIR_PT_SPMIS_UNION_DOMAIN_BUDGET_SWITCH_BOX_RADIUS;

	float luminance_sum = 0.0f;

	for (int offset_y = -radius; offset_y <= radius; offset_y++)
	{
		int source_y = hippt::clamp(0, height - 1, y + offset_y);

		for (int offset_x = -radius; offset_x <= radius; offset_x++)
		{
			int source_x = hippt::clamp(0, width - 1, x + offset_x);

			luminance_sum += ReSTIR_PT_neighbor_budget_switch_luminance(radiance[source_x + source_y * width]);
		}
	}

	float box_mean = luminance_sum / static_cast<float>((2 * radius + 1) * (2 * radius + 1));
	if (box_mean <= 1.0e-6f)
		return;

	hippt::atomic_fetch_add(&counters[0], 1u);

	float luminance = ReSTIR_PT_neighbor_budget_switch_luminance(radiance[x + y * width]);
	if (luminance < RESTIR_PT_SPMIS_UNION_DOMAIN_BUDGET_SWITCH_NEAR_BLACK_FRACTION * box_mean)
		hippt::atomic_fetch_add(&counters[1], 1u);
}

#endif // #ifndef DEVICE_RESTIR_PT_NEIGHBOR_BUDGET_SWITCH_MEASURE_H

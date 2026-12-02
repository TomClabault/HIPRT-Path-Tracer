/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef GBUFFER_DEVICE_H
#define GBUFFER_DEVICE_H

#include "Device/includes/RayVolumeState.h"

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"
#include "HostDeviceCommon/Material/MaterialPacked.h"

/**
 * Lobe record of a pixel for the target function BSDF approximation of the union domain reuse of ReSTIR PT (see
 * SpatialTargetFunctionBSDFApproximation.h), two words loaded together. 'coefficients': bits 0..15 specular_scale (unorm of specular_scale / 4),
 * bits 16..31 unattenuated_diffuse (unorm, rounded up). 'parameters': bits 0..15 fresnel_attenuated_diffuse (unorm, rounded up), bits 16..23 alpha (log
 * code), bits 24..30 Fresnel code, bit 31 metal
 */
struct alignas(8) ReSTIRPTTargetFunctionBSDFApproximationPixelLobeRecord
{
	unsigned int coefficients = 0;
	unsigned int parameters	  = 0;
};

// Structure of arrays for the data contained in the pixels of the GBuffer
//
// If you want the roughness of the pixel (X, Y) = [50, 0] for example,
// get it at materials[50].get_roughness()
struct GBufferDevice
{
	HIPRT_HOST_DEVICE float3_t get_view_direction(float3_t camera_position, int pixel_index) const
	{
#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
		return hippt::normalize(get_view_origin(camera_position, pixel_index) - primary_hit_position[pixel_index]);
#else
		return hippt::normalize(camera_position - primary_hit_position[pixel_index]);
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
	}

#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
	/**
	 * Point that the hit of the pixel is seen from: the camera, or for a mirror G-buffer of the delta replay shift of ReSTIR PT the vertex that the mirror
	 * ray of the pixel starts from
	 */
	HIPRT_HOST_DEVICE float3_t get_view_origin(float3_t camera_position, int pixel_index) const
	{
		if (view_origins != nullptr)
			return view_origins[pixel_index];

		return camera_position;
	}
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE

	DevicePackedEffectiveMaterial* materials = nullptr;

	int* first_hit_prim_index	   = nullptr;
	float3_t* primary_hit_position = nullptr;

	// We need both normals to correct the black fringes from the microfacet
	// model when used with smooth normals / normal mapping
	Octahedral24BitNormalPadded32b* shading_normals	  = nullptr;
	Octahedral24BitNormalPadded32b* geometric_normals = nullptr;

	// Analytic lobe of the pixel material for the target function BSDF approximation of the union domain reuse of ReSTIR PT with the principled BSDF
	// (SpatialTargetFunctionBSDFApproximation.h), written by CameraRays, read with one load by the MIS weights. The padding byte of 'shading_normals' holds
	// the flags of the pixel for that approximation. Only allocated on the GPU while the approximation is used with the principled BSDF, nullptr otherwise
	ReSTIRPTTargetFunctionBSDFApproximationPixelLobeRecord* target_function_bsdf_approximation_lobe_records = nullptr;

	// Only for the mirror G-buffers of the delta replay shift of ReSTIR PT (ReSTIRPTDeltaReplaySettings): per pixel, the point the hit is seen from.
	// nullptr for the camera G-buffers: their hits are seen from the camera
	float3_t* view_origins = nullptr;
};

#endif // #ifndef GBUFFER_DEVICE_H

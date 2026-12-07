#ifndef HOST_DEVICE_COMMON_WAVEFRONT_ROUTING_CONFIGURATION_H
#define HOST_DEVICE_COMMON_WAVEFRONT_ROUTING_CONFIGURATION_H

#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/KernelOptions/DirectLightSamplingOptions.h"
#include "HostDeviceCommon/KernelOptions/KernelOptions.h"

/**
 * Number of material families the paths are sorted into before shading with the BSDF model 'bsdf_model'.
 *
 * The host evaluates it with the compiler options of the kernels, the kernels with their compile-time options
 */
HIPRT_HOST_DEVICE constexpr unsigned int wavefront_material_family_count(int bsdf_model)
{
	return bsdf_model == BSDF_PRINCIPLED ? KernelMaterialSpecializationCount : 1;
}

/**
 * True when the deferred completion of the wavefront path tracer is routed by material family: with the principled BSDF and the NEE estimator
 * whose deferred MIS evaluates the stored light candidates with the material of the previous vertex.
 *
 * The host evaluates it with the compiler options of the kernels, the kernels with their compile-time options
 */
HIPRT_HOST_DEVICE constexpr bool wavefront_routes_deferred_completion_by_material_family(int bsdf_model, int nee_estimator)
{
	return bsdf_model == BSDF_PRINCIPLED && nee_estimator == LSS_RIS_BSDF_AND_LIGHT;
}

struct WavefrontRoutingConfiguration
{
	// Number of material families the paths are sorted into before shading. The material families are only defined
	// for the principled BSDF: the other BSDF models only have the KernelMaterialSpecializationAll family
	unsigned int material_family_count;
	bool route_deferred_completion_by_material_family;
	bool requires_terminal_trace_completion;
};

inline WavefrontRoutingConfiguration get_wavefront_routing_configuration(int bsdf_model, int nee_estimator)
{
	unsigned int material_family_count				  = wavefront_material_family_count(bsdf_model);
	bool route_deferred_completion_by_material_family = wavefront_routes_deferred_completion_by_material_family(bsdf_model, nee_estimator);
	bool requires_terminal_trace_completion = nee_estimator == LSS_BSDF || nee_estimator == LSS_MIS_LIGHT_BSDF || nee_estimator == LSS_RIS_BSDF_AND_LIGHT ||
											  nee_estimator == LSS_LEARNING_TO_CLUSTER_MIS;

	return { material_family_count, route_deferred_completion_by_material_family, requires_terminal_trace_completion };
}

inline bool wavefront_path_strategy_uses_pass(int path_sampling_strategy)
{
	return path_sampling_strategy == PATH_SAMPLING_BSDF_WAVEFRONT;
}

#endif // #ifndef HOST_DEVICE_COMMON_WAVEFRONT_ROUTING_CONFIGURATION_H

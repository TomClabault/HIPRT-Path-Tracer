/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "HIPRT-Orochi/HIPRTOrochiUtils.h"
#include "HostDeviceCommon/KernelOptions/DirectLightSamplingOptions.h"
#include "Renderer/RenderPasses/WavefrontRenderPassCommon.h"
#include "Renderer/RenderPasses/WavefrontRoutingConfiguration.h"
#include "Utils/Debug.h"

#include <algorithm>

unsigned int WavefrontRenderPassCommon::get_material_family_count(const GPUKernelCompilerOptions& compiler_options)
{
	WavefrontRoutingConfiguration configuration =
		get_wavefront_routing_configuration(compiler_options.get_macro_value(GPUKernelCompilerOptions::BSDF_KERNEL_MODEL),
											compiler_options.get_macro_value(GPUKernelCompilerOptions::DIRECT_LIGHT_NEE_ESTIMATOR));

	return configuration.material_family_count;
}

bool WavefrontRenderPassCommon::uses_deferred_material_family_routing(const GPUKernelCompilerOptions& compiler_options)
{
	WavefrontRoutingConfiguration configuration =
		get_wavefront_routing_configuration(compiler_options.get_macro_value(GPUKernelCompilerOptions::BSDF_KERNEL_MODEL),
											compiler_options.get_macro_value(GPUKernelCompilerOptions::DIRECT_LIGHT_NEE_ESTIMATOR));

	return configuration.route_deferred_completion_by_material_family;
}

unsigned int WavefrontRenderPassCommon::get_shadow_work_capacity(unsigned int path_capacity, const GPUKernelCompilerOptions& compiler_options)
{
	if (compiler_options.get_macro_value(GPUKernelCompilerOptions::WAVEFRONT_DEFER_NEE_SHADOW_TRAVERSAL) != KERNEL_OPTION_TRUE)
		return 0;

	int nee_estimator = compiler_options.get_macro_value(GPUKernelCompilerOptions::DIRECT_LIGHT_NEE_ESTIMATOR);

	int sampling_strategy				   = compiler_options.get_macro_value(GPUKernelCompilerOptions::DIRECT_LIGHT_SAMPLING_STRATEGY);
	unsigned int direct_light_sample_count = 1;
	if (sampling_strategy == LSS_BASE_LIGHT_TREE_ATS &&
		compiler_options.get_macro_value(GPUKernelCompilerOptions::LIGHT_TREE_ATS_DO_SPLITTING) == KERNEL_OPTION_TRUE)
		direct_light_sample_count =
			static_cast<unsigned int>(compiler_options.get_macro_value(GPUKernelCompilerOptions::LIGHT_TREE_ATS_SPLITTING_MAX_LIGHT_SAMPLES));
	else if (sampling_strategy == LSS_BASE_LIGHT_TREE_SG &&
			 compiler_options.get_macro_value(GPUKernelCompilerOptions::LIGHT_TREE_SG_DO_SPLITTING) == KERNEL_OPTION_TRUE)
		direct_light_sample_count =
			static_cast<unsigned int>(compiler_options.get_macro_value(GPUKernelCompilerOptions::LIGHT_TREE_SG_SPLITTING_MAX_LIGHT_SAMPLES));

	unsigned int emissive_shadow_count = 0;
	if (nee_estimator == LSS_ONE_LIGHT || nee_estimator == LSS_MIS_LIGHT_BSDF)
		emissive_shadow_count = direct_light_sample_count;
	else if (nee_estimator == LSS_RIS_BSDF_AND_LIGHT || DIRECT_LIGHT_NEE_IS_LEARNING_TO_CLUSTER(nee_estimator))
		emissive_shadow_count = 1;

	unsigned int envmap_shadow_count = 0;

	if (nee_estimator != LSS_NO_DIRECT_LIGHT_SAMPLING &&
		compiler_options.get_macro_value(GPUKernelCompilerOptions::ENVMAP_SAMPLING_STRATEGY) != ESS_NO_SAMPLING)
	{
		envmap_shadow_count = 1;

		if (compiler_options.get_macro_value(GPUKernelCompilerOptions::ENVMAP_SAMPLING_DO_BSDF_MIS) == KERNEL_OPTION_TRUE)
			envmap_shadow_count++;
	}

	if (DIRECT_LIGHT_NEE_IS_LEARNING_TO_CLUSTER(nee_estimator))
		// Learning to cluster can take an envmap NEE sample in addition to its emissive NEE sample at a shading point, whatever the envmap
		// sampling strategy
		envmap_shadow_count = std::max(envmap_shadow_count, 1u);

	return path_capacity * (emissive_shadow_count + envmap_shadow_count);
}

unsigned int WavefrontRenderPassCommon::get_wavefront_block_count(unsigned int path_capacity)
{
	return std::max(1u, std::min((path_capacity + 63u) / 64u, 2048u));
}

unsigned int WavefrontRenderPassCommon::get_shadow_block_count(unsigned int path_capacity)
{
	return (path_capacity + 63u) / 64u;
}

void WavefrontRenderPassCommon::set_nee_deferred_mis_context_byte_size_dirty()
{
	m_nee_deferred_mis_context_byte_size_dirty = true;
}

std::size_t WavefrontRenderPassCommon::compute_nee_deferred_mis_context_byte_size(const std::shared_ptr<GPUKernel>& context_size_kernel)
{
	if (!m_nee_deferred_mis_context_byte_size_dirty)

		return m_nee_deferred_mis_context_byte_size;

	if (!context_size_kernel->has_been_compiled())

		return 0;

	OrochiBuffer<std::size_t> out_size_buffer(1);
	std::size_t* out_size_buffer_pointer = out_size_buffer.get_device_pointer();
	void* launch_args[]					 = { &out_size_buffer_pointer };
	context_size_kernel->launch_synchronous(1, 1, 1, 1, launch_args, 0);

	m_nee_deferred_mis_context_byte_size	   = out_size_buffer.download_data()[0];
	m_nee_deferred_mis_context_byte_size_dirty = false;

	return m_nee_deferred_mis_context_byte_size;
}

std::size_t WavefrontRenderPassCommon::get_nee_deferred_mis_context_byte_size() const
{
	return m_nee_deferred_mis_context_byte_size;
}

bool WavefrontRenderPassCommon::resize_staging_buffers(unsigned int path_capacity,
													   std::size_t ray_volume_state_byte_size,
													   const GPUKernelCompilerOptions& compiler_options,
													   const std::shared_ptr<GPUKernel>& nee_deferred_mis_context_size_kernel)
{
	unsigned int shadow_work_capacity			  = get_shadow_work_capacity(path_capacity, compiler_options);
	bool allocate_resolved_material_control_cache = compiler_options.get_macro_value(GPUKernelCompilerOptions::USE_MATERIAL_TEXTURES) == KERNEL_OPTION_TRUE;
	// Only the principled BSDF classifies the secondary hits into material families: the classification is cached for the shading pass
	bool allocate_current_material_classifications =
		allocate_resolved_material_control_cache && compiler_options.get_macro_value(GPUKernelCompilerOptions::BSDF_KERNEL_MODEL) == BSDF_PRINCIPLED;
	int nee_estimator								  = compiler_options.get_macro_value(GPUKernelCompilerOptions::DIRECT_LIGHT_NEE_ESTIMATOR);
	bool allocate_learning_to_cluster_shadow_sidecars = shadow_work_capacity > 0 && DIRECT_LIGHT_NEE_IS_LEARNING_TO_CLUSTER(nee_estimator);

	if (ray_volume_state_byte_size == 0)
		Debug::debugbreak();

	std::size_t nee_deferred_mis_context_byte_size = compute_nee_deferred_mis_context_byte_size(nee_deferred_mis_context_size_kernel);
	if (nee_deferred_mis_context_byte_size == 0)
	{
		bool had_buffers = m_staging_buffers_allocated;
		free_staging_buffers();

		return had_buffers;
	}

	bool needs_resize = !m_staging_buffers_allocated || m_wavefront_data.path_capacity() != path_capacity ||
						m_wavefront_data.has_resolved_material_control_cache() != allocate_resolved_material_control_cache ||
						m_wavefront_data.has_current_material_classifications() != allocate_current_material_classifications ||
						m_wavefront_data.shadow_work_capacity() != shadow_work_capacity ||
						m_wavefront_data.has_learning_to_cluster_shadow_sidecars() != allocate_learning_to_cluster_shadow_sidecars ||
						m_allocated_ray_volume_state_byte_size != ray_volume_state_byte_size ||
						m_allocated_nee_deferred_mis_context_byte_size != nee_deferred_mis_context_byte_size || m_render_data_host_pinned.size() != 1 ||
						m_zero_host_pinned.size() != KernelMaterialSpecializationCount;
	if (!needs_resize)

		return false;

	free_staging_buffers();

	m_wavefront_data.resize(path_capacity, shadow_work_capacity, ray_volume_state_byte_size, nee_deferred_mis_context_byte_size,
							allocate_resolved_material_control_cache, allocate_current_material_classifications, allocate_learning_to_cluster_shadow_sidecars);
	m_render_data_host_pinned.resize_host_pinned_mem(1);
	// Large enough to reset all the material family counters with a single upload
	m_zero_host_pinned.resize_host_pinned_mem(KernelMaterialSpecializationCount);
	std::fill_n(m_zero_host_pinned.get_host_pinned_pointer(), KernelMaterialSpecializationCount, 0u);

	m_allocated_ray_volume_state_byte_size		   = ray_volume_state_byte_size;
	m_allocated_nee_deferred_mis_context_byte_size = nee_deferred_mis_context_byte_size;
	m_staging_buffers_allocated					   = true;

	return true;
}

void WavefrontRenderPassCommon::free_staging_buffers()
{
	m_wavefront_data.free();
	m_render_data_host_pinned.free_no_error();
	m_zero_host_pinned.free_no_error();

	m_allocated_ray_volume_state_byte_size		   = 0;
	m_allocated_nee_deferred_mis_context_byte_size = 0;
	m_staging_buffers_allocated					   = false;
}

bool WavefrontRenderPassCommon::are_staging_buffers_allocated() const
{
	return m_staging_buffers_allocated;
}

std::size_t WavefrontRenderPassCommon::get_staging_buffers_byte_size() const
{
	return m_wavefront_data.get_byte_size();
}

WavefrontDataHost<OrochiBuffer>& WavefrontRenderPassCommon::get_wavefront_data()
{
	return m_wavefront_data;
}

WavefrontDataDevice WavefrontRenderPassCommon::get_wavefront_data_device(const GPUKernelCompilerOptions& compiler_options)
{
	WavefrontDataDevice wavefront_data_device = m_wavefront_data.to_device();

	// The family-routed deferred completion runs after TracePaths and still needs the family queues of the shaded vertex.
	// TracePaths cannot overwrite them with the families of the new hits in that case so a separate classification pass runs instead
	if (wavefront_data_device.material_family_routing_enabled && !uses_deferred_material_family_routing(compiler_options))
		wavefront_data_device.trace_classifies_material_families = 1;

	return wavefront_data_device;
}

void WavefrontRenderPassCommon::update_render_data_wavefront_data(HIPRTRenderData& render_data,
																  bool pass_used,
																  const GPUKernelCompilerOptions& compiler_options)
{
	if (pass_used && m_staging_buffers_allocated)
		render_data.wavefront_data = get_wavefront_data_device(compiler_options);
	else
		render_data.wavefront_data = WavefrontDataDevice();
}

void WavefrontRenderPassCommon::reset_material_family_counts_async(oroStream_t stream)
{
	if (!m_staging_buffers_allocated)
		return;

	m_wavefront_data.get_material_family_count_buffer().upload_data_async(m_zero_host_pinned.get_host_pinned_pointer(), stream);
}

void WavefrontRenderPassCommon::reset_queue_count_async(unsigned int queue_index, oroStream_t stream)
{
	m_wavefront_data.get_queue_count_buffer(queue_index).upload_data_async(m_zero_host_pinned.get_host_pinned_pointer(), stream);
}

void WavefrontRenderPassCommon::reset_shadow_work_count_async(oroStream_t stream)
{
	m_wavefront_data.get_shadow_work_count_buffer().upload_data_async(m_zero_host_pinned.get_host_pinned_pointer(), stream);
}

void WavefrontRenderPassCommon::reset_shadow_queue_overflow_count_async(oroStream_t stream)
{
	m_wavefront_data.get_shadow_queue_overflow_count_buffer().upload_data_async(m_zero_host_pinned.get_host_pinned_pointer(), stream);
}

void WavefrontRenderPassCommon::prepare_render_data(const HIPRTRenderData& render_data)
{
	m_render_data_host_pinned.get_host_pinned_pointer()[0] = render_data;
}

void WavefrontRenderPassCommon::upload_render_data(GPUKernel& kernel, const char* global_name, oroStream_t stream)
{
	kernel.upload_to_module_global(global_name, m_render_data_host_pinned.get_host_pinned_pointer(), sizeof(HIPRTRenderData), stream);
}

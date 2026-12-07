/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef RENDERER_WAVEFRONT_RENDER_PASS_COMMON_H
#define RENDERER_WAVEFRONT_RENDER_PASS_COMMON_H

#include "Compiler/GPUKernel.h"
#include "Compiler/GPUKernelCompilerOptions.h"
#include "HIPRT-Orochi/OrochiBuffer.h"
#include "HostDeviceCommon/RenderData.h"
#include "Renderer/CPUGPUCommonDataStructures/WavefrontDataHost.h"

#include <cstddef>
#include <memory>

/**
 * Host machinery shared by the render passes that run wavefront kernels on the wavefront data:
 *
 * - the wavefront staging buffers and their sizes,
 * - the material family queues filled by the camera rays pass and their counters,
 * - the render data uploaded to the '__constant__' render data of the wavefront kernels.
 *
 * The kernels themselves are owned by the render pass and are given to the functions of this class as parameters
 */
class WavefrontRenderPassCommon
{
public:
	static unsigned int get_material_family_count(const GPUKernelCompilerOptions& compiler_options);
	static bool uses_deferred_material_family_routing(const GPUKernelCompilerOptions& compiler_options);
	static unsigned int get_shadow_work_capacity(unsigned int path_capacity, const GPUKernelCompilerOptions& compiler_options);

	/**
	 * Number of blocks of 64 threads of the wavefront kernels that loop over the queues of 'path_capacity' paths
	 */
	static unsigned int get_wavefront_block_count(unsigned int path_capacity);
	/**
	 * Number of blocks of 64 threads of the kernels that process one shadow work item per thread
	 */
	static unsigned int get_shadow_block_count(unsigned int path_capacity);

	/**
	 * Must be called whenever the options of the kernels change or when the kernel that computes
	 * the size of the NEE deferred MIS context is compiled: the size depends on the compile options
	 */
	void set_nee_deferred_mis_context_byte_size_dirty();
	/**
	 * Returns the size of the NEE deferred MIS context of one path, computed on the GPU by 'context_size_kernel'
	 * if the options changed since the last call. Returns 0 if 'context_size_kernel' has not been compiled yet
	 */
	std::size_t compute_nee_deferred_mis_context_byte_size(const std::shared_ptr<GPUKernel>& context_size_kernel);
	/**
	 * Returns the size last computed by compute_nee_deferred_mis_context_byte_size(), without launching anything
	 */
	std::size_t get_nee_deferred_mis_context_byte_size() const;

	/**
	 * Allocates or resizes the wavefront staging buffers for 'path_capacity' paths.
	 * Frees them if the size of the NEE deferred MIS context is not known yet.
	 *
	 * Returns true if the buffers were allocated, resized or freed: the render data has to be updated in that case
	 */
	bool resize_staging_buffers(unsigned int path_capacity,
								std::size_t ray_volume_state_byte_size,
								const GPUKernelCompilerOptions& compiler_options,
								const std::shared_ptr<GPUKernel>& nee_deferred_mis_context_size_kernel);
	void free_staging_buffers();
	bool are_staging_buffers_allocated() const;
	std::size_t get_staging_buffers_byte_size() const;

	WavefrontDataHost<OrochiBuffer>& get_wavefront_data();
	WavefrontDataDevice get_wavefront_data_device(const GPUKernelCompilerOptions& compiler_options);
	/**
	 * Writes the wavefront data of this object to 'render_data' if 'pass_used' and the staging buffers are allocated,
	 * the default wavefront data otherwise
	 */
	void update_render_data_wavefront_data(HIPRTRenderData& render_data, bool pass_used, const GPUKernelCompilerOptions& compiler_options);

	void reset_material_family_counts_async(oroStream_t stream);
	void reset_queue_count_async(unsigned int queue_index, oroStream_t stream);
	void reset_shadow_work_count_async(oroStream_t stream);
	void reset_shadow_queue_overflow_count_async(oroStream_t stream);

	/**
	 * Copies 'render_data' to the pinned render data that upload_render_data() uploads to the kernels
	 */
	void prepare_render_data(const HIPRTRenderData& render_data);
	/**
	 * Uploads the render data prepared by prepare_render_data() to the '__constant__' 'global_name' of 'kernel'
	 */
	void upload_render_data(GPUKernel& kernel, const char* global_name, oroStream_t stream);

private:
	bool m_staging_buffers_allocated						   = false;
	std::size_t m_allocated_ray_volume_state_byte_size		   = 0;
	std::size_t m_allocated_nee_deferred_mis_context_byte_size = 0;
	std::size_t m_nee_deferred_mis_context_byte_size		   = 0;
	bool m_nee_deferred_mis_context_byte_size_dirty			   = true;

	WavefrontDataHost<OrochiBuffer> m_wavefront_data;
	// Render data of the wavefront kernels, uploaded to each kernel before its launch
	OrochiBuffer<HIPRTRenderData> m_render_data_host_pinned;
	OrochiBuffer<unsigned int> m_zero_host_pinned;
};

#endif // #ifndef RENDERER_WAVEFRONT_RENDER_PASS_COMMON_H

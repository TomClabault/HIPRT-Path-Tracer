/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Compiler/GPUKernelCompilerOptions.h"
#include "Renderer/GPURenderer.h"
#include "Renderer/RenderPasses/ReSTIRPTRenderPass.h"
#include "UI/ImGui/ImGuiLogger.h"

extern ImGuiLogger g_imgui_logger;

// Host side of the delta replay shift of the union domain reuse, see Device/includes/ReSTIR/PT/DeltaReplay.h

bool ReSTIRPTRenderPass::delta_replay_buffers_needed(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	if (compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_DELTA_REPLAY_SHIFT) != KERNEL_OPTION_TRUE)
		return false;

	if (!is_render_pass_used(compiler_options))
		return false;

	int mis_weight_type = compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_MIS_WEIGHTS_TYPE);

	return render_data.render_settings.restir_pt_settings.do_spmis_union_domain_reuse(mis_weight_type) &&
		   render_data.render_settings.restir_pt_settings.spatial_pass.do_spatial_reuse_pass;
}

bool ReSTIRPTRenderPass::delta_replay_active(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);

	// Switched off by the automatic switch until the next reset
	bool auto_off =
		render_data.render_settings.restir_pt_settings.delta_replay.auto_minimum_reused_share > 0.0f && m_delta_replay_auto_state == DeltaReplayAutoState::OFF;

	return !auto_off && m_delta_replay_pixel_count == pixel_count && delta_replay_buffers_needed(render_data, compiler_options) &&
		   use_spmis_union_domain_kernels(render_data, compiler_options);
}

bool ReSTIRPTRenderPass::pre_render_update_delta_replay_buffers(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options)
{
	unsigned int width		 = static_cast<unsigned int>(render_data.render_settings.render_resolution.x);
	unsigned int height		 = static_cast<unsigned int>(render_data.render_settings.render_resolution.y);
	unsigned int pixel_count = width * height;

	if (!delta_replay_buffers_needed(render_data, compiler_options))
	{
		if (m_delta_replay_pixel_count == 0)
			return false;

		free_delta_replay_buffers();

		return true;
	}

	// Only the levels in use are allocated: every level has a G-buffer, an input and an output reservoir buffer and SPMIS cells of its own
	int levels = hippt::clamp(1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS, render_data.render_settings.restir_pt_settings.delta_replay.levels);
	if (m_delta_replay_pixel_count == pixel_count && m_delta_replay_allocated_levels == levels)
		return false;

	for (int level = 1; level <= RESTIR_PT_DELTA_REPLAY_MAX_LEVELS; level++)
	{
		ReSTIRPTDeltaReplayLevelBuffers& level_buffers = m_delta_replay_levels[level - 1];
		if (level > levels)
		{
			level_buffers.free();

			continue;
		}

		// A level kept at the same resolution keeps its SPMIS cells
		if (m_delta_replay_pixel_count == pixel_count && level <= m_delta_replay_allocated_levels)
			continue;

		level_buffers.resize(width, height);
		level_buffers.compute_cell_variance_next_frame = true;
	}

	m_delta_replay_allocated_levels = levels;
	if (m_delta_replay_pixel_count == pixel_count)
		return true;

	m_delta_replay_exact_radiance.resize(static_cast<int>(pixel_count));
	m_delta_replay_sample_classes.resize(static_cast<int>(pixel_count));
	m_delta_replay_path_levels.resize(static_cast<int>(pixel_count));

	m_delta_replay_frame_counters.resize(2);
	m_delta_replay_frame_counters.memset_whole_buffer(0u);
	m_delta_replay_auto_state = DeltaReplayAutoState::UNKNOWN;

	m_delta_replay_pixel_count = pixel_count;

	return true;
}

void ReSTIRPTRenderPass::free_delta_replay_buffers()
{
	for (ReSTIRPTDeltaReplayLevelBuffers& level_buffers : m_delta_replay_levels)
		level_buffers.free();

	m_delta_replay_exact_radiance.free_no_error();
	m_delta_replay_sample_classes.free_no_error();
	m_delta_replay_path_levels.free_no_error();
	m_delta_replay_frame_counters.free_no_error();
	m_delta_replay_pixel_count		= 0;
	m_delta_replay_allocated_levels = 0;
}

void ReSTIRPTRenderPass::update_render_data_delta_replay(HIPRTRenderData& render_data)
{
	ReSTIRPTDeltaReplaySettings& delta_replay = render_data.render_settings.restir_pt_settings.delta_replay;

	bool allocated = m_delta_replay_pixel_count > 0;

	delta_replay.current_level = 0;
	delta_replay.g_buffers[0]  = render_data.g_buffer;

	for (int level = 1; level <= RESTIR_PT_DELTA_REPLAY_MAX_LEVELS; level++)
	{
		ReSTIRPTDeltaReplayLevelBuffers& level_buffers = m_delta_replay_levels[level - 1];

		// The kernels only read the levels up to ReSTIRPTDeltaReplaySettings::levels, which are allocated
		bool level_allocated = allocated && level <= m_delta_replay_allocated_levels;

		delta_replay.g_buffers[level]					= level_allocated ? level_buffers.get_g_buffer_device() : GBufferDevice();
		delta_replay.delta_factors[level - 1]			= level_allocated ? level_buffers.delta_factors.get_device_pointer() : nullptr;
		delta_replay.own_hits[level - 1]				= level_allocated ? level_buffers.own_hits.get_device_pointer() : nullptr;
		delta_replay.level_input_reservoirs[level - 1]	= level_allocated ? level_buffers.input_reservoirs.get_device_pointer() : nullptr;
		delta_replay.level_output_reservoirs[level - 1] = level_allocated ? level_buffers.output_reservoirs.get_device_pointer() : nullptr;
	}

	delta_replay.exact_radiance = allocated ? m_delta_replay_exact_radiance.get_device_pointer() : nullptr;
	delta_replay.sample_classes = allocated ? m_delta_replay_sample_classes.get_device_pointer() : nullptr;
	delta_replay.frame_counters = allocated ? m_delta_replay_frame_counters.get_device_pointer() : nullptr;

	// Automatic switch: the frame launched last measured the share of reused level-1 mirror points, read it (waits for that frame) and decide
	if (allocated && m_delta_replay_auto_state == DeltaReplayAutoState::MEASURING)
	{
		std::vector<unsigned int> frame_counters = m_delta_replay_frame_counters.download_data();
		m_delta_replay_auto_reused_share		 = frame_counters[1] > 0 ? frame_counters[0] / static_cast<float>(frame_counters[1]) : 0.0f;

		bool switch_on			  = m_delta_replay_auto_reused_share >= delta_replay.auto_minimum_reused_share;
		m_delta_replay_auto_state = switch_on ? DeltaReplayAutoState::ON : DeltaReplayAutoState::OFF;
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Delta replay shift automatic switch: %.4f of the pixels reused at level 1, %s",
								m_delta_replay_auto_reused_share, switch_on ? "on" : "off");
	}

	// The kernels use the shift only with this pointer set (ReSTIR_PT_delta_replay_enabled())
	bool active				 = delta_replay_active(render_data, *m_renderer->get_global_compiler_options());
	delta_replay.path_levels = active ? m_delta_replay_path_levels.get_device_pointer() : nullptr;
}

HIPRTRenderData ReSTIRPTRenderPass::get_delta_replay_level_render_data(const HIPRTRenderData& render_data, int level)
{
	ReSTIRPTDeltaReplayLevelBuffers& level_buffers = m_delta_replay_levels[level - 1];

	HIPRTRenderData level_render_data = render_data;
	level_render_data.g_buffer		  = render_data.render_settings.restir_pt_settings.delta_replay.g_buffers[level];

	// The SPMIS cells of the level (the union domain settings and the per-pixel state of the shadow split kernels stay those of the render data)
	level_buffers.spmis_data.to_device(level_render_data);

	ReSTIRPTSettings& restir_pt_settings			  = level_render_data.render_settings.restir_pt_settings;
	restir_pt_settings.spatial_pass.input_reservoirs  = level_buffers.input_reservoirs.get_device_pointer();
	restir_pt_settings.spatial_pass.output_reservoirs = level_buffers.output_reservoirs.get_device_pointer();
	restir_pt_settings.delta_replay.current_level	  = level;

	ReSTIRPTSPMISUnionDomainSettings& union_domain_settings = restir_pt_settings.spmis_settings.union_domain;
	if (restir_pt_settings.delta_replay.level_visibility_pool_size > 0)
		union_domain_settings.visibility_pool_size = restir_pt_settings.delta_replay.level_visibility_pool_size;

	if (restir_pt_settings.delta_replay.level_neighbor_count > 0)
		union_domain_settings.neighbor_count = restir_pt_settings.delta_replay.level_neighbor_count;

	if (restir_pt_settings.delta_replay.level_canonical_group_count > 0)
		union_domain_settings.canonical_group_count = restir_pt_settings.delta_replay.level_canonical_group_count;

	// The kernels read the budget picked by the automatic switch of the budget before the total neighbor budget
	if (restir_pt_settings.delta_replay.level_total_neighbor_budget > 0)
	{
		union_domain_settings.total_neighbor_budget			 = restir_pt_settings.delta_replay.level_total_neighbor_budget;
		union_domain_settings.switched_total_neighbor_budget = 0;
	}

	return level_render_data;
}

void ReSTIRPTRenderPass::launch_delta_replay_mirror_passes(HIPRTRenderData& render_data)
{
	int levels				 = hippt::clamp(1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS, render_data.render_settings.restir_pt_settings.delta_replay.levels);
	unsigned int pixel_count = static_cast<unsigned int>(m_renderer->m_render_resolution.x * m_renderer->m_render_resolution.y);

	// The measurement of the automatic switch, counted by the level-1 mirror pass of this frame
	OROCHI_CHECK_ERROR(
		oroMemsetD32Async(reinterpret_cast<oroDeviceptr>(m_delta_replay_frame_counters.get_device_pointer()), 0, 2, m_renderer->get_main_stream()));

	if (render_data.render_settings.restir_pt_settings.delta_replay.auto_minimum_reused_share > 0.0f &&
		m_delta_replay_auto_state == DeltaReplayAutoState::UNKNOWN)
		m_delta_replay_auto_state = DeltaReplayAutoState::MEASURING;

	for (int level = 1; level <= levels; level++)
	{
		HIPRTRenderData level_render_data = get_delta_replay_level_render_data(render_data, level);

		// The mirror pass inserts the hashes of the mirror points of the level: the cells of the level are emptied first
		upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_SPMIS_RESET_BUFFERS_KERNEL_ID, level_render_data);
		m_kernels[ReSTIRPTRenderPass::RESTIR_PT_SPMIS_RESET_BUFFERS_KERNEL_ID]->launch_asynchronous(64, 1, pixel_count, 1, nullptr,
																									m_renderer->get_main_stream());

		// Reads the mirror G-buffer of the level before: the levels in order
		upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_DELTA_REPLAY_MIRROR_G_BUFFER_KERNEL_ID, level_render_data);
		m_kernels[ReSTIRPTRenderPass::RESTIR_PT_DELTA_REPLAY_MIRROR_G_BUFFER_KERNEL_ID]->launch_asynchronous(
			KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
			m_renderer->get_main_stream());
	}

	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_DELTA_REPLAY_SPLIT_INPUTS_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_DELTA_REPLAY_SPLIT_INPUTS_KERNEL_ID]->launch_asynchronous(
		KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
		m_renderer->get_main_stream());
}

void ReSTIRPTRenderPass::launch_delta_replay_level_passes(HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options)
{
	int levels = hippt::clamp(1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS, render_data.render_settings.restir_pt_settings.delta_replay.levels);

	for (int level = 1; level <= levels; level++)
	{
		ReSTIRPTDeltaReplayLevelBuffers& level_buffers = m_delta_replay_levels[level - 1];
		HIPRTRenderData level_render_data			   = get_delta_replay_level_render_data(render_data, level);

		// The cells of the level are emptied by the ReSTIR_PT_SPMIS_ResetBuffers before the mirror pass of the level
		launch_spmis_create_reuse_cells_pass(level_render_data, compiler_options, level_buffers.input_reservoirs.get_device_pointer(), level_buffers.spmis_data,
											 level_buffers.compute_cell_variance_next_frame);
		launch_spmis_union_domain_shadow_split_kernels(level_render_data);
	}
}

ReSTIRPTRenderPass::DeltaReplayAutoState ReSTIRPTRenderPass::get_delta_replay_auto_state() const
{
	return m_delta_replay_auto_state;
}

float ReSTIRPTRenderPass::get_delta_replay_auto_reused_share() const
{
	return m_delta_replay_auto_reused_share;
}

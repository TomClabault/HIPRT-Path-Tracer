/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Compiler/GPUKernelCompilerOptions.h"
#include "Renderer/GPURenderer.h"
#include "Renderer/RenderPasses/ReSTIRPTRenderPass.h"
#include "UI/ImGui/ImGuiLogger.h"

extern ImGuiLogger g_imgui_logger;

// Host side of the glossy replay shift of the union domain reuse, see Device/includes/ReSTIR/PT/GlossyReplay.h

const std::vector<std::string>& ReSTIRPTRenderPass::get_glossy_replay_kernel_ids()
{
	static const std::vector<std::string> kernel_ids = {
		ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_PREPASS_KERNEL_ID,	   ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_SPLIT_KERNEL_ID,
		ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_BUILD_LISTS_KERNEL_ID, ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_SELECT_KERNEL_ID,
		ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_EVALUATE_KERNEL_ID,	   ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_COMBINE_KERNEL_ID
	};

	return kernel_ids;
}

bool ReSTIRPTRenderPass::glossy_replay_buffers_needed(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	if (compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_GLOSSY_REPLAY_SHIFT) != KERNEL_OPTION_TRUE)
		return false;

	if (!is_render_pass_used(compiler_options))
		return false;

	int mis_weight_type = compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_MIS_WEIGHTS_TYPE);

	return render_data.render_settings.restir_pt_settings.do_spmis_union_domain_reuse(mis_weight_type) &&
		   render_data.render_settings.restir_pt_settings.spatial_pass.do_spatial_reuse_pass;
}

bool ReSTIRPTRenderPass::glossy_replay_active(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);

	// The shift reads the classes of the selected candidates and the wavefront state of one path tree per pixel
	bool one_path_tree = compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_INITIAL_PATH_TREES_COUNT) == 1;

	// Switched off by the automatic switch until the next reset
	bool auto_off = render_data.render_settings.restir_pt_settings.glossy_replay.auto_minimum_donor_share > 0.0f &&
					m_glossy_replay_auto_state == GlossyReplayAutoState::OFF;

	return !auto_off && m_glossy_replay_pixel_count == pixel_count && one_path_tree && glossy_replay_buffers_needed(render_data, compiler_options) &&
		   use_spmis_union_domain_kernels(render_data, compiler_options);
}

bool ReSTIRPTRenderPass::pre_render_update_glossy_replay_buffers(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options)
{
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);

	if (!glossy_replay_buffers_needed(render_data, compiler_options))
	{
		if (m_glossy_replay_pixel_count == 0)
			return false;

		m_glossy_replay_pixel_parameters.free_no_error();
		m_glossy_replay_bsdf_seeds.free_no_error();
		m_glossy_replay_path_flags.free_no_error();
		m_glossy_replay_own_hits.free_no_error();
		m_glossy_replay_sample_classes.free_no_error();
		m_glossy_replay_inputs.free_no_error();
		m_glossy_replay_tile_glossy_counts.free_no_error();
		m_glossy_replay_tile_glossy_lists.free_no_error();
		m_glossy_replay_tile_donor_counts.free_no_error();
		m_glossy_replay_tile_donor_lists.free_no_error();
		m_glossy_replay_item_pixels.free_no_error();
		m_glossy_replay_item_owners.free_no_error();
		m_glossy_replay_item_targets.free_no_error();
		m_glossy_replay_item_geometries.free_no_error();
		m_glossy_replay_slot_values.free_no_error();
		m_glossy_replay_slot_ucws.free_no_error();
		m_glossy_replay_queue.free_no_error();
		m_glossy_replay_queue_size.free_no_error();
		m_glossy_replay_output_radiance.free_no_error();
		m_glossy_replay_frame_counters.free_no_error();
		m_glossy_replay_pixel_count = 0;

		return true;
	}

	if (m_glossy_replay_pixel_count == pixel_count)
		return false;

	int pixels = static_cast<int>(pixel_count);
	int items  = pixels * RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS;

	m_glossy_replay_pixel_parameters.resize(pixels);
	m_glossy_replay_bsdf_seeds.resize(pixels);
	m_glossy_replay_path_flags.resize(pixels);
	m_glossy_replay_own_hits.resize(pixels);
	m_glossy_replay_sample_classes.resize(pixels);
	m_glossy_replay_inputs.resize(pixels);

	int tile_count_x =
		(static_cast<int>(render_data.render_settings.render_resolution.x) + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;
	int tile_count_y =
		(static_cast<int>(render_data.render_settings.render_resolution.y) + RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE - 1) / RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE;
	int tiles = tile_count_x * tile_count_y;
	m_glossy_replay_tile_glossy_counts.resize(tiles);
	m_glossy_replay_tile_glossy_lists.resize(tiles * RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS);
	m_glossy_replay_tile_donor_counts.resize(tiles);
	m_glossy_replay_tile_donor_lists.resize(tiles * RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS);
	m_glossy_replay_item_pixels.resize(items);
	m_glossy_replay_item_owners.resize(items);
	m_glossy_replay_item_targets.resize(items);
	m_glossy_replay_item_geometries.resize(items);
	m_glossy_replay_slot_values.resize(pixels * RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS);
	m_glossy_replay_slot_ucws.resize(pixels * RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS);
	m_glossy_replay_queue.resize(items);
	m_glossy_replay_queue_size.resize(1);
	m_glossy_replay_output_radiance.resize(pixels);

	m_glossy_replay_path_flags.memset_whole_buffer(0u);

	m_glossy_replay_frame_counters.resize(2);
	m_glossy_replay_frame_counters.memset_whole_buffer(0u);
	m_glossy_replay_auto_state = GlossyReplayAutoState::UNKNOWN;

	m_glossy_replay_pixel_count = pixel_count;

	return true;
}

void ReSTIRPTRenderPass::update_render_data_glossy_replay(HIPRTRenderData& render_data)
{
	ReSTIRPTGlossyReplaySettings& glossy_replay = render_data.render_settings.restir_pt_settings.glossy_replay;

	bool allocated = m_glossy_replay_pixel_count > 0;

	glossy_replay.pixel_parameters = allocated ? m_glossy_replay_pixel_parameters.get_device_pointer() : nullptr;
	glossy_replay.bsdf_seeds	   = allocated ? m_glossy_replay_bsdf_seeds.get_device_pointer() : nullptr;
	glossy_replay.path_flags	   = allocated ? m_glossy_replay_path_flags.get_device_pointer() : nullptr;
	glossy_replay.own_hits		   = allocated ? m_glossy_replay_own_hits.get_device_pointer() : nullptr;
	glossy_replay.sample_classes   = allocated ? m_glossy_replay_sample_classes.get_device_pointer() : nullptr;

	glossy_replay.tile_glossy_counts = allocated ? m_glossy_replay_tile_glossy_counts.get_device_pointer() : nullptr;
	glossy_replay.tile_glossy_lists	 = allocated ? m_glossy_replay_tile_glossy_lists.get_device_pointer() : nullptr;
	glossy_replay.tile_donor_counts	 = allocated ? m_glossy_replay_tile_donor_counts.get_device_pointer() : nullptr;
	glossy_replay.tile_donor_lists	 = allocated ? m_glossy_replay_tile_donor_lists.get_device_pointer() : nullptr;
	glossy_replay.item_pixels		 = allocated ? m_glossy_replay_item_pixels.get_device_pointer() : nullptr;
	glossy_replay.item_owners		 = allocated ? m_glossy_replay_item_owners.get_device_pointer() : nullptr;
	glossy_replay.item_targets		 = allocated ? m_glossy_replay_item_targets.get_device_pointer() : nullptr;
	glossy_replay.item_geometries	 = allocated ? m_glossy_replay_item_geometries.get_device_pointer() : nullptr;
	glossy_replay.slot_values		 = allocated ? m_glossy_replay_slot_values.get_device_pointer() : nullptr;
	glossy_replay.slot_ucws			 = allocated ? m_glossy_replay_slot_ucws.get_device_pointer() : nullptr;
	glossy_replay.queue				 = allocated ? m_glossy_replay_queue.get_device_pointer() : nullptr;
	glossy_replay.queue_size		 = allocated ? m_glossy_replay_queue_size.get_device_pointer() : nullptr;
	glossy_replay.output_radiance	 = allocated ? m_glossy_replay_output_radiance.get_device_pointer() : nullptr;

	// Automatic switch: the frame launched last measured the share of the donors, read it (waits for that frame) and decide
	if (allocated && m_glossy_replay_auto_state == GlossyReplayAutoState::MEASURING)
	{
		std::vector<unsigned int> frame_counters = m_glossy_replay_frame_counters.download_data();
		m_glossy_replay_auto_donor_share		 = frame_counters[1] > 0 ? frame_counters[0] / static_cast<float>(frame_counters[1]) : 0.0f;

		bool switch_on			   = m_glossy_replay_auto_donor_share >= glossy_replay.auto_minimum_donor_share;
		m_glossy_replay_auto_state = switch_on ? GlossyReplayAutoState::ON : GlossyReplayAutoState::OFF;
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Glossy replay shift automatic switch: %.4f of the pixels are donors, %s",
								m_glossy_replay_auto_donor_share, switch_on ? "on" : "off");
	}

	// The kernels use the shift only with this pointer set (ReSTIR_PT_glossy_replay_enabled())
	bool active			 = glossy_replay_active(render_data, *m_renderer->get_global_compiler_options());
	glossy_replay.inputs = active ? m_glossy_replay_inputs.get_device_pointer() : nullptr;

	// The measurement of the automatic switch is counted by the frame launched next, the first one after a reset
	bool measuring_frame		 = active && glossy_replay.auto_minimum_donor_share > 0.0f && m_glossy_replay_auto_state == GlossyReplayAutoState::UNKNOWN;
	glossy_replay.frame_counters = measuring_frame ? m_glossy_replay_frame_counters.get_device_pointer() : nullptr;
}

void ReSTIRPTRenderPass::launch_glossy_replay_prepass(HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options)
{
	if (!glossy_replay_active(render_data, compiler_options))
		return;

	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_PREPASS_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_PREPASS_KERNEL_ID]->launch_asynchronous(
		KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
		m_renderer->get_main_stream());
}

void ReSTIRPTRenderPass::launch_glossy_replay_split_pass(HIPRTRenderData& render_data)
{
	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_SPLIT_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_SPLIT_KERNEL_ID]->launch_asynchronous(
		KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
		m_renderer->get_main_stream());
}

void ReSTIRPTRenderPass::launch_glossy_replay_reuse_passes(HIPRTRenderData& render_data)
{
	unsigned int pixel_count = static_cast<unsigned int>(m_renderer->m_render_resolution.x * m_renderer->m_render_resolution.y);

	OROCHI_CHECK_ERROR(oroMemsetD32Async(reinterpret_cast<oroDeviceptr>(m_glossy_replay_queue_size.get_device_pointer()), 0, 1, m_renderer->get_main_stream()));

	// The measurement of the automatic switch, counted by the build lists kernel of this frame
	if (render_data.render_settings.restir_pt_settings.glossy_replay.frame_counters != nullptr)
	{
		OROCHI_CHECK_ERROR(
			oroMemsetD32Async(reinterpret_cast<oroDeviceptr>(m_glossy_replay_frame_counters.get_device_pointer()), 0, 2, m_renderer->get_main_stream()));
		m_glossy_replay_auto_state = GlossyReplayAutoState::MEASURING;
	}

	OROCHI_CHECK_ERROR(oroMemsetD32Async(reinterpret_cast<oroDeviceptr>(m_glossy_replay_tile_glossy_counts.get_device_pointer()), 0,
										 m_glossy_replay_tile_glossy_counts.size(), m_renderer->get_main_stream()));
	OROCHI_CHECK_ERROR(oroMemsetD32Async(reinterpret_cast<oroDeviceptr>(m_glossy_replay_tile_donor_counts.get_device_pointer()), 0,
										 m_glossy_replay_tile_donor_counts.size(), m_renderer->get_main_stream()));

	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_BUILD_LISTS_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_BUILD_LISTS_KERNEL_ID]->launch_asynchronous(
		KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
		m_renderer->get_main_stream());

	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_SELECT_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_SELECT_KERNEL_ID]->launch_asynchronous(
		KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
		m_renderer->get_main_stream());

	// One thread per pixel: the BVH traversal stack has one slot per pixel. The threads walk the queue with a stride of the pixel count
	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_EVALUATE_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_EVALUATE_KERNEL_ID]->launch_asynchronous(64, 1, pixel_count, 1, nullptr,
																								   m_renderer->get_main_stream());

	upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_COMBINE_KERNEL_ID, render_data);
	m_kernels[ReSTIRPTRenderPass::RESTIR_PT_GLOSSY_REPLAY_COMBINE_KERNEL_ID]->launch_asynchronous(
		KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
		m_renderer->get_main_stream());
}

ReSTIRPTRenderPass::GlossyReplayAutoState ReSTIRPTRenderPass::get_glossy_replay_auto_state() const
{
	return m_glossy_replay_auto_state;
}

float ReSTIRPTRenderPass::get_glossy_replay_auto_donor_share() const
{
	return m_glossy_replay_auto_donor_share;
}

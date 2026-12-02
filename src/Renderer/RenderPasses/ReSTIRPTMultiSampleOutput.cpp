/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Compiler/GPUKernelCompilerOptions.h"
#include "Renderer/GPURenderer.h"
#include "Renderer/RenderPasses/ReSTIRPTRenderPass.h"

// Host side of the multi-sample output of the union domain reuse, see Device/includes/ReSTIR/PT/MultiSampleOutput.h

int ReSTIRPTRenderPass::get_multi_sample_output_pass_count(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	if (compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_MULTI_SAMPLE_OUTPUT) != KERNEL_OPTION_TRUE)
		return 0;

	if (!is_render_pass_used(compiler_options))
		return 0;

	int mis_weight_type = compiler_options.get_macro_value(GPUKernelCompilerOptions::RESTIR_PT_MIS_WEIGHTS_TYPE);

	bool union_domain_reuse = render_data.render_settings.restir_pt_settings.do_spmis_union_domain_reuse(mis_weight_type) &&
							  render_data.render_settings.restir_pt_settings.spatial_pass.do_spatial_reuse_pass;
	if (!union_domain_reuse)
		return 0;

	bool delta_replay = delta_replay_buffers_needed(render_data, compiler_options);
	if (render_data.render_settings.restir_pt_settings.multi_sample_output.only_with_delta_replay && !delta_replay)
		return 0;

	// The pass of the reconnection shift, then the pass of every level of the delta replay shift
	int pass_count = 1;
	if (delta_replay)
		pass_count += hippt::clamp(1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS, render_data.render_settings.restir_pt_settings.delta_replay.levels);

	return pass_count;
}

bool ReSTIRPTRenderPass::multi_sample_output_active(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);

	// Tied to the delta replay shift: off in the frames where the shift does not run (update_render_data_delta_replay() decided it for this frame)
	if (render_data.render_settings.restir_pt_settings.multi_sample_output.only_with_delta_replay && !delta_replay_active(render_data, compiler_options))
		return false;

	// The candidates are written by the union domain kernels of this frame: with the pointers set while these kernels do not run, the shading would read
	// the candidates of an older frame
	return m_multi_sample_output_pixel_count == pixel_count && m_multi_sample_output_allocated_passes > 0 &&
		   use_spmis_union_domain_kernels(render_data, compiler_options);
}

bool ReSTIRPTRenderPass::pre_render_update_multi_sample_output_buffers(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options)
{
	unsigned int pixel_count = static_cast<unsigned int>(render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y);

	int pass_count = get_multi_sample_output_pass_count(render_data, compiler_options);
	if (pass_count == 0)
		pixel_count = 0;

	if (m_multi_sample_output_pixel_count == pixel_count && m_multi_sample_output_allocated_passes == pass_count)
		return false;

	// One candidate list per pass, only for the passes in use
	for (int pass = 0; pass < RESTIR_PT_MULTI_SAMPLE_OUTPUT_PASS_COUNT; pass++)
	{
		if (pass < pass_count)
		{
			m_multi_sample_output_masks[pass].resize(static_cast<int>(pixel_count));
			m_multi_sample_output_pixels[pass].resize(static_cast<int>(pixel_count * RESTIR_PT_MULTI_SAMPLE_OUTPUT_SLOT_COUNT));
			m_multi_sample_output_coefficients[pass].resize(static_cast<int>(pixel_count * RESTIR_PT_MULTI_SAMPLE_OUTPUT_SLOT_COUNT));
		}
		else
		{
			m_multi_sample_output_masks[pass].free_no_error();
			m_multi_sample_output_pixels[pass].free_no_error();
			m_multi_sample_output_coefficients[pass].free_no_error();
		}
	}

	m_multi_sample_output_pixel_count	   = pixel_count;
	m_multi_sample_output_allocated_passes = pass_count;

	return true;
}

void ReSTIRPTRenderPass::update_render_data_multi_sample_output(HIPRTRenderData& render_data)
{
	ReSTIRPTMultiSampleOutputSettings& multi_sample_output = render_data.render_settings.restir_pt_settings.multi_sample_output;

	// The kernels use the multi-sample output of a pass only with its pointers set (ReSTIR_PT_multi_sample_output_writes_candidates())
	bool active = multi_sample_output_active(render_data, *m_renderer->get_global_compiler_options());

	for (int pass = 0; pass < RESTIR_PT_MULTI_SAMPLE_OUTPUT_PASS_COUNT; pass++)
	{
		bool pass_active = active && pass < m_multi_sample_output_allocated_passes;

		multi_sample_output.candidate_masks[pass]		 = pass_active ? m_multi_sample_output_masks[pass].get_device_pointer() : nullptr;
		multi_sample_output.candidate_pixels[pass]		 = pass_active ? m_multi_sample_output_pixels[pass].get_device_pointer() : nullptr;
		multi_sample_output.candidate_coefficients[pass] = pass_active ? m_multi_sample_output_coefficients[pass].get_device_pointer() : nullptr;
	}

	multi_sample_output.pixel_count = active ? m_multi_sample_output_pixel_count : 0;
}

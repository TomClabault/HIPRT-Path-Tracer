/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Compiler/GPUKernelCompilerOptions.h"
#include "Renderer/GPURenderer.h"
#include "Renderer/RenderPasses/ReSTIRPTRenderPass.h"
#include "UI/ImGui/ImGuiLogger.h"

extern ImGuiLogger g_imgui_logger;

// Host side of the automatic switch of the neighbor budget of the union domain reuse, see ReSTIRPTSPMISUnionDomainSettings::
// budget_switch_maximum_near_black_share and Device/kernels/ReSTIR/PT/NeighborBudgetSwitchMeasure.h

bool ReSTIRPTRenderPass::neighbor_budget_switch_used(const HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options) const
{
	return render_data.render_settings.restir_pt_settings.spmis_settings.union_domain.budget_switch_maximum_near_black_share > 0.0f &&
		   use_spmis_union_domain_kernels(render_data, compiler_options);
}

void ReSTIRPTRenderPass::update_render_data_neighbor_budget_switch(HIPRTRenderData& render_data)
{
	ReSTIRPTSPMISUnionDomainSettings& union_domain_settings = render_data.render_settings.restir_pt_settings.spmis_settings.union_domain;

	union_domain_settings.switched_total_neighbor_budget = 0;
	union_domain_settings.budget_switch_counters		 = nullptr;

	if (!neighbor_budget_switch_used(render_data, *m_renderer->get_global_compiler_options()))
	{
		m_neighbor_budget_switch_counters.free_no_error();

		return;
	}

	if (m_neighbor_budget_switch_counters.size() == 0)
		m_neighbor_budget_switch_counters.resize(2);

	// The frame launched last rendered with the total neighbor budget: measure its radiance and decide the budget until the next reset
	if (m_neighbor_budget_switch_state == NeighborBudgetSwitchState::MEASURING)
	{
		union_domain_settings.budget_switch_counters = m_neighbor_budget_switch_counters.get_device_pointer();

		// On the main stream, after the shading of the frame launched last, which wrote the radiance
		OROCHI_CHECK_ERROR(
			oroMemsetD32Async(reinterpret_cast<oroDeviceptr>(m_neighbor_budget_switch_counters.get_device_pointer()), 0, 2, m_renderer->get_main_stream()));
		upload_render_data(ReSTIRPTRenderPass::RESTIR_PT_NEIGHBOR_BUDGET_SWITCH_MEASURE_KERNEL_ID, render_data);
		m_kernels[ReSTIRPTRenderPass::RESTIR_PT_NEIGHBOR_BUDGET_SWITCH_MEASURE_KERNEL_ID]->launch_asynchronous(
			KernelBlockWidthHeight, KernelBlockWidthHeight, m_renderer->m_render_resolution.x, m_renderer->m_render_resolution.y, nullptr,
			m_renderer->get_main_stream());

		OROCHI_CHECK_ERROR(oroStreamSynchronize(m_renderer->get_main_stream()));
		std::vector<unsigned int> counters = m_neighbor_budget_switch_counters.download_data();

		// No lit pixel: nothing that more candidates could improve
		m_neighbor_budget_switch_near_black_share = counters[0] > 0 ? counters[1] / static_cast<float>(counters[0]) : 1.0f;

		bool switch_on				   = m_neighbor_budget_switch_near_black_share < union_domain_settings.budget_switch_maximum_near_black_share;
		m_neighbor_budget_switch_state = switch_on ? NeighborBudgetSwitchState::ON : NeighborBudgetSwitchState::OFF;
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO,
								"Neighbor budget automatic switch: %.4f of the %u lit pixels near-black, %s (total neighbor budget %d)",
								m_neighbor_budget_switch_near_black_share, counters[0], switch_on ? "on" : "off",
								switch_on ? union_domain_settings.budget_switch_total_neighbor_budget : union_domain_settings.total_neighbor_budget);

		union_domain_settings.budget_switch_counters = nullptr;
	}

	if (m_neighbor_budget_switch_state == NeighborBudgetSwitchState::ON)
		union_domain_settings.switched_total_neighbor_budget = union_domain_settings.budget_switch_total_neighbor_budget;
}

ReSTIRPTRenderPass::NeighborBudgetSwitchState ReSTIRPTRenderPass::get_neighbor_budget_switch_state() const
{
	return m_neighbor_budget_switch_state;
}

float ReSTIRPTRenderPass::get_neighbor_budget_switch_near_black_share() const
{
	return m_neighbor_budget_switch_near_black_share;
}

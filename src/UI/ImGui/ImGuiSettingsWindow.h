/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef IMGUI_SETTINGS_WINDOW_H
#define IMGUI_SETTINGS_WINDOW_H

#include "Compiler/GPUKernelCompilerOptions.h"
#include "UI/ImGui/ImGuiRendererPerformancePreset.h"
#include "UI/PerformanceMetricsComputer.h"

#include "imgui.h"

#include <functional>

class RenderWindow;
class GPURenderer;

class ImGuiSettingsWindow
{
public:
	static const char* TITLE;
	static const float BASE_SIZE;
	// Tooltip of the envmap sampling settings that learning to cluster overrides
	static const char* ENVMAP_SAMPLED_BY_LEARNING_TO_CLUSTER_TOOLTIP;

	void set_render_window(RenderWindow* render_window);
	void set_status_text(const std::string& new_status_text);
	std::string get_status_text() const;

	void draw();

	void draw_header();
	static void draw_camera_panel_static(const std::string& panel_title, RenderWindow* render_window, std::shared_ptr<GPURenderer> renderer);

private:
	void draw_render_settings_panel();
	void draw_render_stopping_conditions_panel();
	void draw_russian_roulette_options();
	void display_view_selector();
	bool display_view_disabled(DisplayViewType display_view_type);
	void display_view_tooltip(DisplayViewType display_view_type);
	void display_view_disabled_action(DisplayViewType display_view_type);
	void apply_performance_preset(ImGuiRendererSettingsPreset performance_preset);
	void draw_camera_panel();
	// Static because we call this method from other ImGui classes to be able
	// to render the same panel
	void draw_environment_panel();
	void load_new_envmap(const std::string& filepath);
	void load_new_scene(std::string filepath);

	void draw_sampling_panel();
	// Applies the settings that the current NEE estimator depends on (light sampling strategy, light tree spatial lobes, envmap sampling, ...).
	// Does not recompile the kernels
	void apply_nee_estimator_dependent_settings();
	void draw_material_settings_panel();
	void draw_ris_settings_panel();
	void draw_ReSTIR_PG_settings_panel();
	void draw_ltc_settings_panel();
	void draw_light_tree_ATS_settings_panel();
	void draw_light_tree_SG_settings_panel();
	void draw_illumination_aware_kd_tree_panel();
	void draw_learning_to_cluster_many_lights_panel();

	void draw_ReSTIR_PT_neighbor_heuristics_panel();
	void draw_ReSTIR_PT_temporal_reuse_panel();
	void draw_ReSTIR_PT_spatial_reuse_panel();
	void draw_ReSTIR_PT_bias_correction_panel();
	bool compute_ReSTIR_PT_using_SPMIS_boolean();
	bool compute_ReSTIR_PT_using_SPMIS_union_domain_boolean();
	void draw_ReSTIR_PT_SPMIS_settings_panel();
	void draw_ReSTIR_PT_delta_replay_panel();
	void draw_ReSTIR_PT_glossy_replay_panel();
	void draw_ReSTIR_PT_initial_candidates_panel();

	void draw_next_event_estimation_plus_plus_panel();
	bool use_nee_plus_plus_checkbox(const std::string& text = "Use NEE++");
	void draw_principled_bsdf_energy_conservation();

	void draw_denoiser_panel();
	void draw_post_process_panel();
	void draw_quality_panel();
	void draw_microfacet_model_regularization_tree();

	void toggle_gmon();

	void draw_performance_settings_panel();
	void draw_perf_metric_specific_panel(std::shared_ptr<PerformanceMetricsComputer> perf_metrics,
										 const std::string& perf_metrics_key,
										 const std::string& label);
	template <class... Args>
	std::string format_perf_metrics_tooltip_line(const std::string& label,
												 const std::string& suffix,
												 const std::string& longest_header_for_padding,
												 const std::string& formatter_after_header,
												 const Args&... args);

	void draw_performance_metrics_panel();
	void draw_memory_metrics_panel();
	/**
	 * Draws one row of the memory metrics table and returns whether its tree node is open
	 */
	static bool draw_memory_metrics_table_row(const std::string& label, size_t byte_size, size_t total_byte_size, ImGuiTreeNodeFlags tree_node_flags);
	/**
	 * Sorts the (name, byte size) entries of the memory metrics table by decreasing size
	 */
	static bool compare_memory_metrics_entries(const std::pair<std::string, size_t>& first, const std::pair<std::string, size_t>& second);
	static std::string format_memory_size(size_t byte_size);
	void draw_shader_kernels_panel();
	void draw_debug_panel();

	RenderWindow* m_render_window = nullptr;

	std::shared_ptr<ApplicationSettings> m_application_settings				 = nullptr;
	std::shared_ptr<GPURenderer> m_renderer									 = nullptr;
	std::shared_ptr<OpenImageDenoiser> m_render_window_denoiser				 = nullptr;
	std::shared_ptr<PerformanceMetricsComputer> m_render_window_perf_metrics = nullptr;

	ImVec2 m_current_size;

	// This is a status text that anyone can be modify (asynchronously = race conditions)
	// to display a message in the settings window.
	//
	// This is mostly used by RenderPasses to indicate if some kind of preprocessing of the scene
	// is currently running for example
	std::string m_status_text = "";
};

#endif // #ifndef IMGUI_SETTINGS_WINDOW_H

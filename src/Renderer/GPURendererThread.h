/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef GPU_RENDERER_THREAD_H
#define GPU_RENDERER_THREAD_H

#include "Renderer/RenderPasses/RenderGraph.h"
#include "RenderPasses/DisplayPostProcessRenderPass.h"
#include "RenderPasses/FillGBufferRenderPass.h"
#include "RenderPasses/GMoNRenderPass.h"
#include "RenderPasses/HierarchicalAdaptiveSamplingRenderPass.h"
#include "RenderPasses/IlluminationAwareKDTreeRenderPass.h"
#include "RenderPasses/MegaKernelRenderPass.h"
#include "RenderPasses/NEEPlusPlusRenderPass.h"
#include "RenderPasses/ReSTIRPGRenderPass.h"
#include "RenderPasses/ReSTIRPTRenderPass.h"
#include "RenderPasses/SSBNPermutationRenderPass.h"
#include "RenderPasses/WavefrontRenderPass.h"

#include "HostDeviceCommon/RenderData.h"

#include <atomic>
#include <condition_variable>
#include <memory>

class GPURenderer;
class RenderWindow;

class GPURendererThread
{
public:
	static const std::string RENDER_GRAPH_FULL_NAME;
	static const std::string RENDER_GRAPH_INTERACTIVITY_NAME;

public:
	GPURendererThread() {}

	void init(RenderWindow* render_window, GPURenderer* renderer);

	void start();
	void render_thread_function();

	/**
	 * Resizes the render graphs of this render thread
	 */
	void resize(int new_width, int new_height);

	void reset(bool reset_by_camera_movement);

	/**
	 * Initializes and compiles the kernels
	 */
	void setup_render_graphs();

	void request_frame(HIPRTRenderData& render_data_for_frame, GPUKernelCompilerOptions& compiler_options_for_frame);
	void request_exit();
	/**
	 * If a frame is currently being computed, this function blocks until the frame has been rendered
	 */
	void wait_on_render_completion();
	/**
	 * If a frame is currently being computed, blocks until the frame has been rendered or until 'timeout_ms' milliseconds
	 * have passed, whichever comes first.
	 *
	 * Returns true if no frame is being computed anymore when the function returns
	 */
	bool wait_on_render_completion_for(float timeout_ms);
	/**
	 * Returns true if a frame has been requested and its completion callback hasn't run yet
	 */
	bool frame_in_flight();

	/**
	 * This function is in charge of updating various "dynamic attributes/properties/buffers" of the renderer before rendering a frame.
	 *
	 * These "dynamic attributes/properties/buffers" can be the adaptive sampling buffers for example.
	 *
	 * It will be checked each whether or not the adaptive sampling buffers need to be
	 * allocated or freed and action will be taken accordingly. This function basically enables a
	 * nice behavior of the application in which the renderer "automatically" reacts to changes
	 * that could be made (through the ImGui interface for example) so that it is always in the
	 * correct state. Said othrewise, this function can be seen as a centralized place for updating
	 * various stuff of the renderer instead of having to scatter these update calls everywhere
	 * in the code.
	 *
	 * The 'delta_time' parameter should be how much time passed, in milliseconds, since the last
	 * call to pre_frame_render_update()
	 */
	void pre_frame_render_update(float delta_time);

	/**
	 * This function increments some counters (such as the number of samples rendered so far) after a
	 * sample has been rendered
	 */
	void post_sample_update(HIPRTRenderData& render_data, GPUKernelCompilerOptions& compiler_options);

	/**
	 * Updates stuff after a whole frame has been rendered
	 */
	void post_frame_update();

	/**
	 * Renders a frame asynchronously.
	 * Querry frame_render_done() to know whether or not the frame has completed or not.
	 */
	void render();

	/**
	 * This renders a frame by calling all the path tracing kernels.
	 */
	void render_internal();

	void set_active_render_graph(RenderGraph* graph);
	RenderGraph& get_active_render_graph();

	std::unordered_map<std::string, RenderGraph>& get_render_graphs();
	const std::unordered_map<std::string, RenderGraph>& get_render_graphs() const;

	std::shared_ptr<GMoNRenderPass> get_gmon_render_pass();
	std::shared_ptr<GMoNRenderPass> get_gmon_render_pass() const;
	std::shared_ptr<SSBNPermutationRenderPass> get_ssbn_permutation_render_pass();
	std::shared_ptr<NEEPlusPlusRenderPass> get_NEE_plus_plus_render_pass();
	std::shared_ptr<ReSTIRPTRenderPass> get_ReSTIR_PT_render_pass();
	std::shared_ptr<ReSTIRPGRenderPass> get_ReSTIR_PG_render_pass();
	std::shared_ptr<IlluminationAwareKDTreeRenderPass> get_illumination_aware_kd_tree_render_pass();

	/**
	 * Returns false if the frame queued asynchronously by a previous call to render()
	 * isn't finished yet.
	 * Returns true if the frame is completed
	 */
	bool frame_render_done();

	/**
	 * Returns the GPU time, in milliseconds, of all the samples of the last frame rendered, measured on the main stream
	 */
	float get_last_frame_GPU_time() const;

private:
	/**
	 * Resets the value of the status buffers on the device
	 */
	void internal_pre_render_update_clear_device_status_buffers();

	/**
	 * This function evaluates whether the renderer needs the adaptive
	 * sampling buffers or not. If the buffers are needed (because the
	 * adaptive sampling or the stop noise pixel threshold is enabled for example),
	 * then the buffer will be allocated so that they can be used by the shader.
	 * If they are not needed, they will be freed to save some VRAM.
	 */
	void internal_pre_render_update_adaptive_sampling_buffers();

	/**
	 * Allocates/frees the global buffer for BVH traversal when UseSharedStackBVHTraversal is TRUE
	 */
	void internal_pre_render_update_global_stack_buffer();

private:
	RenderWindow* m_render_window = nullptr;

	GPURenderer* m_renderer = nullptr;
	// This is the render data structure that is going to be used for all
	// render pass dispatches to avoid concurrency races with the ImGui UI
	//
	// The render data structure of the renderer (which is the structure that the UI modifies)
	// is copied into this structure when a frame is requested and this copied structure is then
	// used for all render pass dispatches.
	//
	// Doing the copy and only using the copy ensures that the structure isn't modified by the UI
	// while some render passes are doing their rendering (which could happen if render passes were
	// reading directly from the render data structure of the renderer which the UI modifies)
	HIPRTRenderData m_render_data_for_frame;
	// Same for the compiler options
	GPUKernelCompilerOptions m_compiler_options_for_frame;

	std::unordered_map<std::string, RenderGraph> m_render_graphs;
	RenderGraph* m_active_render_graph = nullptr;

	// Whether or not the frame queued on the GPU by the last call to render()
	// is done rendering or not
	bool m_frame_rendered = true;

	// Recorded on the main stream around each sample. The kernels forked to other streams (the material family kernels) join the
	// main stream before the end of the sample so the interval between these two events is the GPU time of the whole sample,
	// with the overlapped kernels counted once. The sum of the execution times of the kernels would count the overlapped time
	// once per kernel
	oroEvent_t m_sample_start_event = nullptr;
	oroEvent_t m_sample_stop_event	= nullptr;
	// GPU time of all the samples of the last frame rendered, in milliseconds
	float m_last_frame_GPU_time = 0.0f;

	std::thread m_render_std_thread;

	std::condition_variable m_render_condition_variable;
	std::mutex m_render_mutex;

	std::condition_variable m_render_completed_condition_variable;
	std::mutex m_render_completex_mutex;

	// Atomic so that frame_in_flight() reads it without locking. The completion callback still writes it under m_render_completex_mutex: the
	// waits on m_render_completed_condition_variable would otherwise miss a notification sent between their check and their sleep
	std::atomic<bool> m_currently_rendering = false;
	bool m_frame_requested					= false;
	bool m_exit_requested					= false;
};

#endif // #ifndef GPU_RENDERER_THREAD_H

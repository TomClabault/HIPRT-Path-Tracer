/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef RENDER_WINDOW_H
#define RENDER_WINDOW_H

#include "OpenGL/OpenGLProgram.h"
#include "Renderer/Baker/GPUBaker.h"
#include "Renderer/GPURenderer.h"
#include "Renderer/OpenImageDenoiser.h"
#include "UI/ApplicationSettings.h"
#include "UI/ApplicationState.h"
#include "UI/DisplayView/DisplaySettings.h"
#include "UI/DisplayView/DisplayViewEnum.h"
#include "UI/DisplayView/DisplayViewSystem.h"
#include "UI/ImGui/ImGuiRenderer.h"
#include "UI/Interaction/RenderWindowKeyboardInteractor.h"
#include "UI/Interaction/RenderWindowMouseInteractor.h"
#include "UI/PerformanceMetricsComputer.h"
#include "UI/Screenshoter.h"
#include "Utils/CommandlineArguments.h"

#include "GL/glew.h"
#include "GLFW/glfw3.h"

class RenderWindow
{
public:
	static const std::string PERF_METRICS_CPU_OVERHEAD_TIME_KEY;

	RenderWindow(int width, int height, std::shared_ptr<HIPRTOrochiCtx> hiprt_oro_ctx);
	~RenderWindow();

	void init_glfw(int window_width, int window_height);
	void init_gl(int width, int height);

	static void APIENTRY
	gl_debug_output_callback(GLenum source, GLenum type, GLuint id, GLenum severity, GLsizei length, const GLchar* message, const void* userParam);
	void resize(int pixels_width, int pixels_height);
	/**
	 * Resizes the viewport at the beginning of the next frame (see apply_queued_resize())
	 */
	void queue_resize(int pixels_width, int pixels_height);
	void change_resolution_scaling(float new_scaling);

	int get_width();
	int get_height();
	bool is_interacting();

	RenderWindowKeyboardInteractor& get_keyboard_interactor();
	std::shared_ptr<RenderWindowMouseInteractor> get_mouse_interactor();

	std::shared_ptr<ApplicationSettings> get_application_settings();
	std::shared_ptr<ApplicationState> get_application_state();
	std::shared_ptr<GPURenderer> get_renderer();
	std::shared_ptr<GPUBaker> get_baker();
	std::shared_ptr<OpenImageDenoiser> get_denoiser();
	std::shared_ptr<PerformanceMetricsComputer> get_performance_metrics();
	std::shared_ptr<Screenshoter> get_screenshoter();
	std::shared_ptr<ImGuiRenderer> get_imgui_renderer();

	std::shared_ptr<DisplayViewSystem> get_display_view_system();
	DisplaySettings& get_display_settings();

	/**
	 * Translates the camera along its X and Y axis by translation_x and translation_y respectively.
	 *
	 * If scale_translation is true, translation_x and translation_y are scaled by the delta time of
	 * the application and the camera speed before the translation is applied to the camera. You may
	 * want to set scale_translation to false when translation the camera with a mouse pan and scale it
	 * manually by a predefined arbitrary factor
	 */
	void update_renderer_view_translation(float translation_x, float translation_y, bool scale_translation);
	void update_renderer_view_zoom(float offset, bool scale_delta_time);
	void update_renderer_view_rotation(float offset_x, float offset_y);

	/**
	 * Returns true if the renderer is not sampling the image anymore.
	 * This can be the case if all pixels have converged according to
	 * adaptive sampling or if the maximum number of samples specified by
	 * the user has been reached or if the maximum render time has been reached, etc...
	 */
	bool is_rendering_done();
	bool needs_viewport_refresh();
	/**
	 * Computes how long to wait between each viewport
	 * refresh given the current render time
	 *
	 * For a total current render time less than 1s, this returns 0.0f for example,
	 * meaning that the viewport should always immediately be refreshed.
	 *
	 * ...
	 *
	 * See the function for the rest of the delays
	 */
	float get_viewport_refresh_delay_ms();
	/**
	 * Returns the time in milliseconds before the next viewport refresh when rendering offline.
	 *
	 * Returns 0.0f if not rendering offline (i.e. rendering realtime)
	 */
	float get_time_ms_before_viewport_refresh();
	void reset_render();
	void set_render_dirty(bool render_dirty);
	/**
	 * When offline rendering, the viewport isn't always refreshed at each frame because
	 * refreshing consumes resources
	 */
	void set_force_viewport_refresh(bool force_viewport_refresh);

	/**
	 * Sets the status text of the ImGui UI to indicate some kind of information to the user.
	 */
	void set_ImGui_status_text(const std::string& status_text);
	void clear_ImGui_status_text();

	float& get_current_render_time_ms();
	float get_samples_per_second();
	/**
	 * Computes the number of samples per second as seen from the render window. "As seen by the render window"
	 * means that the GPU stall percentage is taken into account for example
	 */
	float compute_samples_per_second();
	/**
	 * Returns how long the GPU has to stall for before next frame according to the application settings
	 */
	float compute_GPU_stall_duration();

	/**
	 * Returns the time in milliseconds of the last UI frame (decoupled from the renderer's frame)
	 */
	float get_UI_delta_time();

	/**
	 * 'sample_checkpoints': with 'output_filepath', sample counts below 'render_samples' at which the render is also written, see
	 * get_sample_checkpoint_output_filepath()
	 */
	void run(const std::string& output_filepath = "", int render_samples = 0, const std::vector<int>& sample_checkpoints = {});
	/**
	 * '<output stem>_<sample_count>spp<extension>'
	 */
	static std::string get_sample_checkpoint_output_filepath(const std::string& output_filepath, int sample_count);
	void render();
	/**
	 * Denoises the color framebuffer if necessary (according to ImGui
	 * parameters such as denoiser sample skip, only denoise when rendering done, ...)
	 *
	 * Returns true if denoising occured and if the application needs to display the denoised data.
	 * False otherwise.
	 *
	 * That return value can be usedf to decide whether or not we need to upload to denoised data
	 * to OpenGL or not (we need to upload it if something new was denoised AND the application
	 * wants to display the denoised data. This condition corresponds exactly to the returned value)
	 */
	bool denoise();

	// TODO: why is this not in linux mouse interactor only and why is it in renderwindow ?
	std::pair<float, float> get_cursor_position()
	{
		return m_cursor_position;
	}

	void set_cursor_position(std::pair<float, float> new_cursor_position)
	{
		m_cursor_position = new_cursor_position;
	}

private:
	/**
	 * The window is created with the size of the requested viewport plus the base sizes of the
	 * settings and log windows but the docking layout also takes some space (tab bar of the viewport,
	 * splitters, ...) so the viewport ends up a bit smaller than what was requested on the commandline.
	 *
	 * This function grows / shrinks the GLFW window by the missing amount, once the docking layout
	 * has settled, so that the viewport (and thus the render resolution) is exactly the requested one
	 */
	void correct_window_size_for_requested_viewport();

	/**
	 * True while the viewport size still changes over the first frames of the main loop: the docking layout settles and
	 * 'correct_window_size_for_requested_viewport()' resizes the window. The renderer is neither resized nor asked for frames
	 * meanwhile: a frame rendered at one of these transient resolutions would be thrown away, after a slow resize of all the
	 * renderer buffers. The renderer was allocated at the requested resolution in the constructor and renders directly at
	 * the final viewport size.
	 *
	 * Returns false while the window is minimized and after 'MAX_VIEWPORT_SETTLING_FRAMES' frames so that a viewport that
	 * never settles does not keep the renderer from rendering
	 */
	bool is_viewport_settling() const;

	// Applies the resize queued by queue_resize(), if any. A resize queued while the viewport is settling is held until it
	// has settled, see 'is_viewport_settling()'
	void apply_queued_resize();

	/**
	 * Paces the main loop: returns when the renderer completes the frame it is rendering or when one UI refresh period
	 * has passed since 'previous_frame_start_time', whichever comes first. Sleeps until the end of that period if no frame
	 * is being rendered and no completed frame is waiting to be processed.
	 *
	 * The completion of a frame is processed (and the next frame queued) as soon as it happens instead of at the
	 * next iteration of a loop paced by the vertical blank
	 */
	void wait_for_frame_completion_or_UI_refresh(uint64_t previous_frame_start_time);

	// How many times at most the window is resized to reach the requested viewport size.
	// If the requested size still isn't reached after that (window larger than the screen
	// for example), the viewport just keeps the size it has
	static constexpr int MAX_WINDOW_SIZE_CORRECTIONS = 3;
	// Frames of the main loop after which the renderer renders even if the viewport size has not settled yet.
	// The docking layout and the window size corrections settle in about a dozen frames at most
	static constexpr int MAX_VIEWPORT_SETTLING_FRAMES = 60;

	int m_viewport_width, m_viewport_height;

	// Viewport size asked for on the commandline
	int m_requested_viewport_width, m_requested_viewport_height;
	// Size of the ImGui viewport at the previous frame, used to detect that the docking layout has settled
	int m_previous_frame_viewport_width = 0, m_previous_frame_viewport_height = 0;
	int m_window_size_correction_count = 0;
	bool m_window_size_correction_done = false;
	// Frames of the main loop spent so far waiting for the viewport size to settle, see 'is_viewport_settling()'
	int m_viewport_settling_frame_count = 0;

	// True between a resize of the renderer and the launch of the first frame at the new resolution.
	// The renderer buffers then still hold the image of the previous resolution: displaying them
	// with the new resolution reads the rows with the wrong width and shows a torn image
	bool m_renderer_buffers_hold_previous_resolution = false;

	// Longest time between two iterations of the main loop: the refresh period of the primary monitor
	float m_UI_refresh_period_ms = 1000.0f / 60.0f;
	// Whether a frame of the renderer was in flight right after the last call to render() of the main loop. If it was, its
	// completion still has to be processed
	bool m_frame_pending_after_render = false;

	// Viewport size queued by queue_resize(), applied at the beginning of the next frame
	bool m_resize_queued	  = false;
	int m_queued_resize_width = 0, m_queued_resize_height = 0;

	/**
	 * Denoises the renderer framebuffer using the OpenGL interop buffers.
	 *
	 * Using the OpenGL interop buffers greatly improves the performance of the
	 * denoiser but they seem to be a bit slower to manipulate from the path
	 * tracing shaders --> a bit slower path tracing performance.
	 *
	 * This may only be true on AMD GPUs though where the OpenGL interop driver implementation
	 * seems to be pretty bad
	 *
	 * This function should not be called directly. ::denoise() should be called
	 * and it will take care of calling the right function depending on the value
	 * of ApplicationSettings::denoiser_use_interop_buffers
	 */
	float denoise_interop_buffers();

	/**
	 * Denoises the renderer framebuffer not using the OpenGL interop buffers.
	 *
	 * This makes the denoising more expensive but increases path tracing performance
	 * a bit (on AMD GPUs at least)
	 *
	 * This function should not be called directly. ::denoise() should be called
	 * and it will take care of calling the right function depending on the value
	 * of ApplicationSettings::denoiser_use_interop_buffers
	 */
	float denoise_no_interop_buffers();

	// All the settings of the application (that can, for the most part, be controlled
	// through ImGui)
	std::shared_ptr<ApplicationSettings> m_application_settings;
	std::shared_ptr<ApplicationState> m_application_state;

	std::shared_ptr<GPURenderer> m_renderer;
	std::shared_ptr<GPUBaker> m_gpu_baker;
	std::shared_ptr<OpenImageDenoiser> m_denoiser;
	std::shared_ptr<PerformanceMetricsComputer> m_perf_metrics;
	std::shared_ptr<Screenshoter> m_screenshoter;

	// Encapsulates the handling of display views
	std::shared_ptr<DisplayViewSystem> m_display_view_system;
	DisplaySettings m_display_settings;

	GLFWwindow* m_glfw_window;
	std::shared_ptr<ImGuiRenderer> m_imgui_renderer;

	std::shared_ptr<RenderWindowMouseInteractor> m_mouse_interactor;
	RenderWindowKeyboardInteractor m_keyboard_interactor;

	std::pair<float, float> m_cursor_position;
};

#endif // #ifndef RENDER_WINDOW_H

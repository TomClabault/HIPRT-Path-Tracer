/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Image/Image.h"
#include "Compiler/GPUKernelCompiler.h"
#include "Renderer/BVH.h"
#include "Renderer/Compute/RadixSort.h"
#include "Renderer/CPURenderer.h"
#include "Renderer/GPURenderer.h"
#include "Scene/Camera.h"
#include "Scene/SceneParser.h"
#include "Threads/ThreadFunctions.h"
#include "Threads/ThreadManager.h"
#include "UI/RenderWindow.h"
#include "Utils/CommandlineArguments.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

extern ImGuiLogger g_imgui_logger;
extern GPUKernelCompiler g_gpu_kernel_compiler;

#define GPU_RENDER 1

int main(int argc, char* argv[])
{
	CommandlineArguments cmd_arguments = CommandlineArguments::process_command_line_args(argc, argv);
	if (cmd_arguments.no_shader_cache)
		g_gpu_kernel_compiler.set_shader_cache_usage_override(GPUKernelCompiler::ShaderCacheUsageOverride::FORCE_SHADER_CACHE_OFF);

	int width  = cmd_arguments.render_width;
	int height = cmd_arguments.render_height;

	std::chrono::high_resolution_clock::time_point start_scene, start_full;
	std::chrono::high_resolution_clock::time_point stop_scene, stop_full;
	Scene parsed_scene;
	SceneParserOptions options(cmd_arguments.scene_file_path);

	options.override_aspect_ratio = (float)width / height;
	start_scene					  = std::chrono::high_resolution_clock::now();
	start_full					  = std::chrono::high_resolution_clock::now();
	Assimp::Importer assimp_importer;
	SceneParser::parse_scene_file(cmd_arguments.scene_file_path, assimp_importer, parsed_scene, options);
	stop_scene = std::chrono::high_resolution_clock::now();

	g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Scene geometry parsed in %ldms",
							std::chrono::duration_cast<std::chrono::milliseconds>(stop_scene - start_scene).count());
	g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Reading envmap %s...", cmd_arguments.skysphere_file_path.c_str());

	// TODO we only need 3 channels for the envmap but the only supported formats are 1, 2, 4 channels in HIP/CUDA, not 3
	Image32Bit envmap_image;
	ThreadManager::start_thread(ThreadManager::ENVMAP_LOAD_FROM_DISK_THREAD, ThreadFunctions::read_envmap, std::ref(envmap_image),
								cmd_arguments.skysphere_file_path, 4, true);
#if GPU_RENDER
	std::shared_ptr<HIPRTOrochiCtx> hiprt_orochi_ctx = std::make_shared<HIPRTOrochiCtx>(0);

	RenderWindow render_window(width, height, hiprt_orochi_ctx);

	std::shared_ptr<GPURenderer> renderer	   = render_window.get_renderer();
	renderer->get_render_settings().nb_bounces = cmd_arguments.bounces;
	// The default of the render settings structure is evaluated for 0 bounces (russian roulette from the first bounce on) and the "RR min depth" setting
	// of the UI only derives it from the bounce count while the "Render Settings" panel is drawn: derived here for the frames rendered before that panel
	// is first opened
	renderer->get_render_settings().russian_roulette_min_depth = std::min(5, cmd_arguments.bounces / 2);
	renderer->set_envmap(envmap_image, cmd_arguments.skysphere_file_path);
	renderer->set_camera(parsed_scene.camera);
	renderer->set_scene(parsed_scene);
	renderer->set_scene_filepath(cmd_arguments.scene_file_path);

	// Joining everyone before starting the render except the precompilation threads
	ThreadManager::join_all_threads();

	if (cmd_arguments.only_compile_shaders)
	{
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "All shaders compiled, exiting...");

		return 0;
	}

	parsed_scene.print_statistics(std::cout);

	stop_full = std::chrono::high_resolution_clock::now();
	g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Full scene parsed & built in %ldms",
							std::chrono::duration_cast<std::chrono::milliseconds>(stop_full - start_full).count());

	// We don't need the scene anymore, we can free it now (freeing the ASSIMP scene data)
	assimp_importer.FreeScene();
	// Freeing the renderer's scene data (i.e. the data converted from ASSIMP)
	parsed_scene = Scene();
	envmap_image.free();

	render_window.run(cmd_arguments.output_filepath, cmd_arguments.render_samples, cmd_arguments.sample_checkpoints);
#else  // #if GPU_RENDER

	g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "[%dx%d]: %d samples ; %d bounces\n\n", width, height, cmd_arguments.render_samples,
							cmd_arguments.bounces);

	CPURenderer cpu_renderer(width, height);
	cpu_renderer.get_render_settings().nb_bounces		 = cmd_arguments.bounces;
	cpu_renderer.get_render_settings().samples_per_frame = cmd_arguments.render_samples;
	// The default of the render settings structure is evaluated for 0 bounces, derived from the bounce count as the GPU renderer does
	cpu_renderer.get_render_settings().russian_roulette_min_depth = std::min(5, cmd_arguments.bounces / 2);
	cpu_renderer.set_envmap(envmap_image);
	cpu_renderer.set_camera(parsed_scene.camera);

	cpu_renderer.set_scene(parsed_scene);
	cpu_renderer.setup_buffers();
	cpu_renderer.update_render_data();

	ThreadManager::join_all_threads();

	parsed_scene.print_statistics(std::cout);

	stop_full = std::chrono::high_resolution_clock::now();
	std::cout << "Full scene & textures parsed in " << std::chrono::duration_cast<std::chrono::milliseconds>(stop_full - start_full).count() << "ms"
			  << std::endl;
	cpu_renderer.render();
	cpu_renderer.tonemap(2.2f, 1.8f);

	cpu_renderer.get_framebuffer().write_image_png("CPU_RT_output.png");
#endif // #if GPU_RENDER

	return 0;
}

/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Compiler/GPUKernelCompiler.h"
#include "Compiler/GPUKernelCompilerOptions.h"
#include "Compiler/GPUKernelCompilerWindowProcess.h"
#include "Compiler/GPUKernelCompilerWindowProcessCompilationRequest.h"
#include "HIPRT-Orochi/HIPRTOrochiUtils.h"
#include "UI/ImGui/ImGuiLogger.h"
#include "Utils/Utils.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>

GPUKernelCompiler g_gpu_kernel_compiler;
extern ImGuiLogger g_imgui_logger;

void GPUKernelCompiler::enable_compilation_warnings(std::shared_ptr<HIPRTOrochiCtx> hiprt_orochi_ctx, std::vector<std::string>& compiler_options)
{
	if (std::string(hiprt_orochi_ctx->device_properties.name).find("NVIDIA") == std::string::npos)
	{
		// AMD compiler warning suppressors

		compiler_options.push_back("-Wall");
		compiler_options.push_back("-Weverything");
		compiler_options.push_back("-Wno-old-style-cast");
		/*compiler_options.push_back("-Wno-reorder-ctor");
		compiler_options.push_back("-Wno-c++98-compat");
		compiler_options.push_back("-Wno-c++98-compat-pedantic");
		compiler_options.push_back("-Wno-reserved-macro-identifier");
		compiler_options.push_back("-Wno-extra-semi-stmt");
		compiler_options.push_back("-Wno-reserved-identifier");
		compiler_options.push_back("-Wno-reserved-identifier");
		compiler_options.push_back("-Wno-float-conversion");
		compiler_options.push_back("-Wno-implicit-float-conversion");
		compiler_options.push_back("-Wno-implicit-int-float-conversion");
		compiler_options.push_back("-Wno-deprecated-copy-with-user-provided-copy");
		compiler_options.push_back("-Wno-disabled-macro-expansion");
		compiler_options.push_back("-Wno-float-equal");
		compiler_options.push_back("-Wno-sign-compare");
		compiler_options.push_back("-Wno-padded");
		compiler_options.push_back("-Wno-sign-conversion");
		compiler_options.push_back("-Wno-gnu-zero-variadic-macro-arguments");
		compiler_options.push_back("-Wno-missing-variable-declarations");*/
	}
}

int GPUKernelCompiler::compute_automatic_shared_stack_size(int compiled_register_count,
														   int compiled_shared_bytes,
														   int compiled_stack_size,
														   int workgroup_thread_count)
{
	// RDNA 3, wave32: 1536 VGPRs and 16 wave slots per SIMD, VGPRs allocated in granules of 24; 128 KB of LDS and 64 wave slots per
	// workgroup processor (4 SIMDs), LDS allocated in granules of 512 bytes
	constexpr int VGPRS_PER_SIMD		  = 1536;
	constexpr int VGPR_ALLOCATION_GRANULE = 24;
	constexpr int WAVE_SLOTS_PER_SIMD	  = 16;
	constexpr int LDS_BYTES_PER_WGP		  = 131072;
	constexpr int LDS_ALLOCATION_GRANULE  = 512;
	constexpr int SIMDS_PER_WGP			  = 4;
	constexpr int LANES_PER_WAVE		  = 32;
	// Past this depth the stack holds the traversals of the scenes the renderer loads without spilling to the global stack in any
	// measurable amount, so a deeper one only grows the shared memory of the workgroup for nothing: a kernel at 216 registers (7 waves,
	// which leaves room for a 36-entry stack) was measurably slower with one that deep than with 16 entries
	constexpr int MAX_STACK_SIZE = 16;
	constexpr int MIN_STACK_SIZE = 4;

	int stack_bytes_per_group = compiled_stack_size * workgroup_thread_count * static_cast<int>(sizeof(int));

	// A kernel that does not declare the stack cannot be sized: its shared memory does not contain one
	int other_shared_bytes = compiled_shared_bytes - stack_bytes_per_group;
	if (other_shared_bytes < 0)
		return compiled_stack_size;

	int register_granules = (compiled_register_count + VGPR_ALLOCATION_GRANULE - 1) / VGPR_ALLOCATION_GRANULE;
	if (register_granules <= 0)
		return compiled_stack_size;

	int waves_allowed_by_registers = hippt::min(WAVE_SLOTS_PER_SIMD, VGPRS_PER_SIMD / (register_granules * VGPR_ALLOCATION_GRANULE));
	int waves_per_group			   = (workgroup_thread_count + LANES_PER_WAVE - 1) / LANES_PER_WAVE;

	// Groups that must be resident on one workgroup processor for its 4 SIMDs to reach the wave count the registers allow
	int groups_needed_per_wgp = (waves_allowed_by_registers * SIMDS_PER_WGP + waves_per_group - 1) / waves_per_group;
	if (groups_needed_per_wgp <= 0)
		return compiled_stack_size;

	int shared_bytes_budget_per_group = (LDS_BYTES_PER_WGP / groups_needed_per_wgp) / LDS_ALLOCATION_GRANULE * LDS_ALLOCATION_GRANULE;

	int stack_bytes_budget	 = shared_bytes_budget_per_group - other_shared_bytes;
	int automatic_stack_size = hippt::clamp(MIN_STACK_SIZE, MAX_STACK_SIZE, stack_bytes_budget / (workgroup_thread_count * static_cast<int>(sizeof(int))));

	return automatic_stack_size;
}

oroFunction_t GPUKernelCompiler::compile_kernel(GPUKernel& kernel,
												const GPUKernelCompilerOptions& kernel_compiler_options,
												std::shared_ptr<HIPRTOrochiCtx> hiprt_orochi_ctx,
												hiprtFuncNameSet* function_name_sets,
												int num_geom_types,
												int num_ray_types,
												bool use_cache,
												const std::string& additional_cache_key,
												bool silent,
												oroModule_t* module_out)
{
	int compiled_register_count = 0;
	int compiled_shared_bytes	= 0;

	oroFunction_t kernel_function =
		compile_kernel_once(kernel, kernel_compiler_options, hiprt_orochi_ctx, function_name_sets, num_geom_types, num_ray_types, use_cache,
							additional_cache_key, silent, module_out, 0, &compiled_register_count, &compiled_shared_bytes);

	if (kernel_function == nullptr)
		return nullptr;

	// The stack of the first compilation is the one the options ask for; the registers and the shared memory it reports are what the
	// automatic size is derived from. A second compilation is only needed when that size differs, and each size has its own shader cache
	// entry, so the extra compilation is paid once per kernel per build
	int compiled_stack_size	   = kernel_compiler_options.get_macro_value(GPUKernelCompilerOptions::SHARED_STACK_BVH_TRAVERSAL_SIZE);
	int workgroup_thread_count = kernel_compiler_options.get_macro_value(GPUKernelCompilerOptions::SHARED_STACK_BVH_TRAVERSAL_BLOCK_SIZE);

	int automatic_stack_size =
		GPUKernelCompiler::compute_automatic_shared_stack_size(compiled_register_count, compiled_shared_bytes, compiled_stack_size, workgroup_thread_count);

	// Only a deeper stack is compiled again: a kernel that declares shared memory without declaring a traversal stack cannot be told apart
	// from one whose stack is small and whose other shared memory is large, and for it the size below is meaningless. Such a kernel always
	// comes out of the computation with a size smaller than the one it was compiled with, because the shared memory it declares and that the
	// computation takes for a stack already fills the budget
	if (automatic_stack_size <= compiled_stack_size)
		return kernel_function;

	oroFunction_t resized_kernel_function =
		compile_kernel_once(kernel, kernel_compiler_options, hiprt_orochi_ctx, function_name_sets, num_geom_types, num_ray_types, use_cache,
							additional_cache_key, silent, module_out, automatic_stack_size, &compiled_register_count, &compiled_shared_bytes);

	// The kernel compiled with the size the options ask for is valid, so a failure of the resized compilation is not fatal
	return resized_kernel_function != nullptr ? resized_kernel_function : kernel_function;
}

oroFunction_t GPUKernelCompiler::compile_kernel_once(GPUKernel& kernel,
													 const GPUKernelCompilerOptions& kernel_compiler_options,
													 std::shared_ptr<HIPRTOrochiCtx> hiprt_orochi_ctx,
													 hiprtFuncNameSet* function_name_sets,
													 int num_geom_types,
													 int num_ray_types,
													 bool use_cache,
													 const std::string& additional_cache_key,
													 bool silent,
													 oroModule_t* module_out,
													 int forced_shared_stack_size,
													 int* out_compiled_register_count,
													 int* out_compiled_shared_bytes)
{
	std::string kernel_file_path							= kernel.get_kernel_file_path();
	std::string kernel_function_name						= kernel.get_kernel_function_name();
	const std::vector<std::string>& additional_include_dirs = GPUKernel::COMMON_ADDITIONAL_KERNEL_INCLUDE_DIRS;
	std::vector<std::string> compiler_options				= kernel_compiler_options.get_relevant_macros_as_std_vector_string(&kernel);

	// The last definition of a macro on the command line is the one the compiler keeps, so the forced stack size overrides the one the
	// options of the kernel carry, and it also makes the shader cache key of this compilation its own
	if (forced_shared_stack_size > 0)
		compiler_options.push_back("-D " + GPUKernelCompilerOptions::SHARED_STACK_BVH_TRAVERSAL_SIZE + "=" + std::to_string(forced_shared_stack_size));

#ifndef OROCHI_ENABLE_CUEW
	compiler_options.push_back("-O3");
	compiler_options.push_back("-g");
	compiler_options.push_back("-ggdb");
	compiler_options.push_back("-gdwarf-5");
	compiler_options.push_back("-fstandalone-debug");
	compiler_options.push_back("-Wno-constant-logical-operand");
	compiler_options.push_back("-Wno-tautological-compare");
	compiler_options.push_back("-fno-hip-fp32-correctly-rounded-divide-sqrt");
#else  // #ifndef OROCHI_ENABLE_CUEW
	// Adding CUDA toolkit includes for device side includes such as cuda_fp16
	compiler_options.push_back(std::string("-I") + CUDA_TOOLKIT_PATH + "/include");
#endif // #ifndef OROCHI_ENABLE_CUEW

	// enable_compilation_warnings(hiprt_orochi_ctx, compiler_options);
	// compiler_options.push_back("-g");
	// compiler_options.push_back("-ggdb");

#ifndef _WIN32
	use_cache = false;
#endif // _WIN32

	auto start = std::chrono::high_resolution_clock::now();

	hiprtApiFunction trace_function_out = nullptr;
	hiprtApiModule trace_module_out		= nullptr;

	bool use_shader_cache;
	if (m_shader_cache_force_usage == GPUKernelCompiler::ShaderCacheUsageOverride::FORCE_SHADER_CACHE_OFF)
		use_shader_cache = false;
	else if (m_shader_cache_force_usage == GPUKernelCompiler::ShaderCacheUsageOverride::FORCE_SHADER_CACHE_ON)
		use_shader_cache = true;
	else
		use_shader_cache = use_cache;

#ifdef _WIN32
	if (use_shader_cache)
	{
		GPUKernelCompilerWindowProcessCompilationRequest request = GPUKernelCompilerWindowProcess::make_window_process_compilation_request(
			kernel, additional_include_dirs, compiler_options, num_geom_types, num_ray_types, use_shader_cache, function_name_sets, additional_cache_key,
			*hiprt_orochi_ctx);
		if (!GPUKernelCompilerWindowProcess::compile(request))
		{
			g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_ERROR, "Unable to compile kernel \"%s\" in the worker process. Cannot continue.",
									kernel_function_name.c_str());

			return nullptr;
		}
	}
#endif // _WIN32 // #ifdef _WIN32

	// The worker process performs the expensive compilation separately, so it can run in parallel with other worker processes.
	// The worker process compiles the kernel and fills the HIPRT cache. The parent process must load the cached binary
	// in its own HIPRT context because function and module handles cannot be shared between processes.
	std::unique_lock<std::mutex> lock(m_compile_mutex, std::defer_lock);
#ifndef _WIN32
	lock.lock();
#else
	if (!use_shader_cache)
		lock.lock();
#endif // _WIN32 // #ifndef _WIN32
	hiprtError compile_status = HIPPTOrochiUtils::build_trace_kernel(hiprt_orochi_ctx->hiprt_ctx, kernel_file_path, kernel_function_name, trace_function_out,
																	 additional_include_dirs, compiler_options, num_geom_types, num_ray_types, use_shader_cache,
																	 function_name_sets, additional_cache_key, &trace_module_out);
	if (compile_status != hiprtError::hiprtSuccess)
	{
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_ERROR, "Unable to compile kernel \"%s\". Cannot continue.", kernel_function_name.c_str());

		return nullptr;
	}

	oroFunction kernel_function = reinterpret_cast<oroFunction>(trace_function_out);

	if (module_out != nullptr)
		*module_out = reinterpret_cast<oroModule_t>(trace_module_out);

	if (kernel.is_precompiled())
	{
		// Updating the logs
		m_precompiled_kernels_compilation_ended++;

		g_imgui_logger.update_line(ImGuiLogger::BACKGROUND_KERNEL_COMPILATION_LINE_NAME, "Compiling kernel permutations in the background... [%d / %d]",
								   m_precompiled_kernels_compilation_ended.load(), m_precompiled_kernels_parsing_started.load());
	}

	auto stop = std::chrono::high_resolution_clock::now();

	// Setting the current context is necessary because getting
	// functions attributes necessitates calling CUDA/HIP functions
	// which need their context to be current if not calling from
	// the main thread (which we are not if we are compiling kernels on multithreads)
	OROCHI_CHECK_ERROR(oroCtxSetCurrent(hiprt_orochi_ctx->orochi_ctx));

	int nb_reg	  = GPUKernel::get_kernel_attribute(kernel_function, ORO_FUNC_ATTRIBUTE_NUM_REGS);
	int nb_shared = GPUKernel::get_kernel_attribute(kernel_function, ORO_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES);
	int nb_local  = GPUKernel::get_kernel_attribute(kernel_function, ORO_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES);

	if (out_compiled_register_count != nullptr)
		*out_compiled_register_count = nb_reg;

	if (out_compiled_shared_bytes != nullptr)
		*out_compiled_shared_bytes = nb_shared;

	if (!silent)
		g_imgui_logger.add_line(
			ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Kernel \"%s\" compiled in %ldms.\n\t[Registers, Shared memory, Local memory] = [%d, %d, %d]\n",
			kernel.get_kernel_name().c_str(), std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count(), nb_reg, nb_shared, nb_local);

	return kernel_function;
}

std::string GPUKernelCompiler::find_in_include_directories(const std::string& include_name, const std::vector<std::string>& include_directories)
{
	for (const std::string& include_directory : include_directories)
	{
		std::string add_slash = include_directory[include_directory.length() - 1] != '/' ? "/" : "";
		std::string file_path = include_directory + add_slash + include_name;

		std::ifstream try_open_file(file_path);
		if (try_open_file.is_open())

			return file_path;
	}

	return "";
}

void GPUKernelCompiler::read_includes_of_file(const std::string& include_file_path,
											  const std::vector<std::string>& include_directories,
											  std::unordered_set<std::string>& output_includes)
{
	std::ifstream include_file(include_file_path);
	if (include_file.is_open())
	{
		std::string line;
		while (std::getline(include_file, line))
		{
			if (line.starts_with("#include "))
			{
				size_t find_start = line.find('<');
				if (find_start == std::string::npos)
				{
					// Trying to find a quote instead
					find_start = line.find('"');
					if (find_start == std::string::npos)
						// Couldn't find a quote either, ill-formed include
						continue;
				}

				size_t find_end = line.rfind('>');
				if (find_end == std::string::npos)
				{
					// Trying to find a quote instead
					find_end = line.rfind('"');
					if (find_end == std::string::npos)
						// Couldn't find a quote either, ill-formed include
						continue;
				}

				// We found the include string, now we're going to check whether it can be found
				// in the given includes directories (which contain the only includes that we're
				// interested in)

				// Include file with leading Device/includes/... or whatever folder the include may come from
				std::string full_include_name = line.substr(find_start + 1, find_end - find_start - 1);

				// We have only the file name (which looks like "MyInclude.h" for example), let's see
				// if it can be found in the include directories
				std::string include_file_path = find_in_include_directories(full_include_name, include_directories);
				if (!include_file_path.empty())
					// Adding to file path that can directly be opened in an std::ifstream
					output_includes.insert(include_file_path);
			}
			else
				continue;
		}
	}
	else
	{
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_ERROR, "Could not generate additional cache key for kernel with path \"%s\": %s",
								include_file_path.c_str(), strerror(errno));

		Debug::debugbreak();
	}
}

std::vector<std::string> GPUKernelCompiler::get_includes_of_file(const std::string& filepath, std::string& file_modification_time)
{
	std::chrono::time_point modification_time = std::filesystem::last_write_time(filepath);
	file_modification_time					  = std::to_string(modification_time.time_since_epoch().count());

	// Held until the function returns, the file reading included: see 'm_includes_cache_mutex'
	std::lock_guard<std::mutex> lock(m_includes_cache_mutex);

	auto cache_find = m_filepath_to_includes_cache.find(filepath);
	if (cache_find != m_filepath_to_includes_cache.end() && cache_find->second.modification_time == file_modification_time)
		// Cache hit
		return cache_find->second.includes;

	std::unordered_set<std::string> includes;
	read_includes_of_file(filepath, GPUKernel::COMMON_ADDITIONAL_KERNEL_INCLUDE_DIRS, includes);

	FileIncludesCacheEntry& cache_entry = m_filepath_to_includes_cache[filepath];
	cache_entry.modification_time		= file_modification_time;
	// Kept in the iteration order of the set: the include graph walks visit the includes in that order and the additional
	// cache key of a kernel depends on the order in which its includes are first visited
	cache_entry.includes = std::vector<std::string>(includes.begin(), includes.end());

	return cache_entry.includes;
}

std::unordered_set<std::string> GPUKernelCompiler::read_option_macro_of_file(const std::string& filepath, const std::string& file_modification_time)
{
	// We don't to read into the cache while someone may be writing to it (at the end of this function)
	// so we lock.
	//
	// The cache is shared to all threads using this GPUKernelCompiler so we're locking that operation.
	// The lock is destroyed when the function returns: it is held while the file is read, see 'm_includes_cache_mutex'
	std::lock_guard<std::mutex> lock(m_option_macro_cache_mutex);

	auto cache_timestamp_find = m_filepath_to_options_macros_cache_timestamp.find(filepath);
	if (cache_timestamp_find != m_filepath_to_options_macros_cache_timestamp.end() && cache_timestamp_find->second == file_modification_time)
	{
		// Cache hit
		return m_filepath_to_option_macros_cache[filepath];
	}

	std::unordered_set<std::string> option_macros;

	std::ifstream include_file(filepath);
	if (include_file.is_open())
	{
		std::string line;
		while (std::getline(include_file, line))
			for (const std::string& existing_macro_option : GPUKernelCompilerOptions::ALL_MACROS_NAMES)
				if (line.find(existing_macro_option) != std::string::npos)
					option_macros.insert(existing_macro_option);
	}
	else
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_ERROR, "Could not open file \"%s\" for reading option macros used by that file: %s",
								filepath.c_str(), strerror(errno));

	// Updating the cache
	m_filepath_to_option_macros_cache[filepath]			   = option_macros;
	m_filepath_to_options_macros_cache_timestamp[filepath] = file_modification_time;

	return option_macros;
}

std::string GPUKernelCompiler::get_additional_cache_key(GPUKernel& kernel)
{
	m_additional_cache_key_started++;

	std::unordered_set<std::string> already_processed_includes;
	// Last modification time of each processed include, read while walking the include graph
	std::unordered_map<std::string, std::string> includes_modification_times;
	std::deque<std::string> yet_to_process_includes;
	yet_to_process_includes.push_back(kernel.get_kernel_file_path());

	// HIPRT injects this header internally, outside the kernel's explicit include graph.
	yet_to_process_includes.push_back(std::string(KERNEL_COMPILER_ADDITIONAL_INCLUDE) + "/hiprt/impl/hiprt_device_impl.h");

	while (!yet_to_process_includes.empty())
	{
		std::string current_file = yet_to_process_includes.front();
		yet_to_process_includes.pop_front();

		if (already_processed_includes.find(current_file) != already_processed_includes.end())
			// We've already processed that file
			continue;

		already_processed_includes.insert(current_file);

		std::vector<std::string> new_includes;
		std::string file_modification_time;

		// TODO this exception here should probably go up a level so that we can know that the kernel compilation failed --> set the kernel function to nullptr
		// --> do try to launch the kernel (otherwise this will probably crash the driver)
		try
		{
			new_includes = get_includes_of_file(current_file, file_modification_time);
		}
		catch (std::filesystem::filesystem_error e)
		{
			g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_ERROR,
									"HIPKernelCompiler - Unable to open include file \"%s\" for shader cache validation: %s", current_file.c_str(), e.what());

			m_additional_cache_key_ended++;
			// Notifying the condition variable that's used to
			// avoid exiting the application with ongoing IO operations
			m_read_macros_cv.notify_all();

			return "";
		}

		includes_modification_times[current_file] = file_modification_time;

		for (const std::string& new_include : new_includes)
			yet_to_process_includes.push_back(new_include);
	}

	// The cache key is going to be the concatenation of the last modified times of all the includes
	// that the kernel file we just parsed depends on. That way, if any dependency of this kernel has
	// been modified, the cache key will be different and the cache will be invalidated.
	std::string final_cache_key = "";

	for (const std::string& include : already_processed_includes)
		final_cache_key += includes_modification_times[include];

	m_additional_cache_key_ended++;
	// Notifying the condition variable that's used to
	// avoid exiting the application with ongoing IO operations
	m_read_macros_cv.notify_all();

	return final_cache_key;
}

std::set<std::string> GPUKernelCompiler::get_option_macros_used_by_kernel(const GPUKernel& kernel)
{
	if (kernel.is_precompiled())
		// If this kernel is being precompiled, we can increment the counter
		// used for logging
		m_precompiled_kernels_parsing_started++;

	// The number of threads reading kernel files at the same time is limited by the cache mutexes held while
	// 'get_includes_of_file()' and 'read_option_macro_of_file()' read a file, otherwise we may get some
	// "Too many files open!" error. The include graph walks of the kernels compiled in parallel run concurrently
	std::unordered_set<std::string> already_processed_includes;
	// Last modification time of each processed include that could be read, filled while walking the include graph
	std::unordered_map<std::string, std::string> includes_modification_times;
	std::deque<std::string> yet_to_process_includes;
	yet_to_process_includes.push_back(kernel.get_kernel_file_path());

	while (!yet_to_process_includes.empty())
	{
		std::string current_file = yet_to_process_includes.front();
		yet_to_process_includes.pop_front();

		if (already_processed_includes.find(current_file) != already_processed_includes.end())
			// We've already processed that file
			continue;
		else if (current_file.find("HostDeviceCommon/KernelOptions") != std::string::npos)
			// Ignoring kernel options files when looking for option macros
			continue;
		else if (current_file.find("Device/") == std::string::npos && current_file.find("HostDeviceCommon/") == std::string::npos)
			// Excluding files that are not in the Device/ or HostDeviceCommon/ folder because we're only
			// interested in kernel files, not CPU C++ files
			continue;

		already_processed_includes.insert(current_file);

		std::vector<std::string> new_includes;
		std::string file_modification_time;

		try
		{
			new_includes = get_includes_of_file(current_file, file_modification_time);
		}
		catch (std::filesystem::filesystem_error e)
		{
			g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_ERROR,
									"HIPKernelCompiler - Unable to open include file \"%s\" for option macros analyzing: %s", current_file.c_str(), e.what());

			continue;
		}

		includes_modification_times[current_file] = file_modification_time;

		for (const std::string& new_include : new_includes)
			yet_to_process_includes.push_back(new_include);
	}

	std::set<std::string> option_macro_names;

	for (const std::pair<const std::string, std::string>& include_and_modification_time : includes_modification_times)
	{
		std::unordered_set<std::string> include_option_macros =
			read_option_macro_of_file(include_and_modification_time.first, include_and_modification_time.second);
		for (const std::string& option_macro : include_option_macros)
			option_macro_names.insert(option_macro);
	}

	m_read_macros_cv.notify_all();

	if (kernel.is_precompiled())
	{
		// If this kernel is being precompiled, we can increment the counter
		// used for logging
		m_precompiled_kernels_parsing_ended++;

		// And update the log line
		g_imgui_logger.update_line(ImGuiLogger::BACKGROUND_KERNEL_PARSING_LINE_NAME, "Parsing kernel permutations in the background... [%d / %d]",
								   m_precompiled_kernels_parsing_ended.load(), m_precompiled_kernels_parsing_started.load());
	}

	return option_macro_names;
}

void GPUKernelCompiler::wait_compiler_file_operations()
{
	std::mutex mutex;
	std::unique_lock<std::mutex> lock(mutex);

	m_read_macros_cv.wait(lock, [this]() { return m_precompiled_kernels_parsing_started == m_precompiled_kernels_parsing_ended; });
	m_read_macros_cv.wait(lock, [this]() { return m_additional_cache_key_started == m_additional_cache_key_ended; });
}

GPUKernelCompiler::ShaderCacheUsageOverride GPUKernelCompiler::get_shader_cache_usage_override() const
{
	return m_shader_cache_force_usage;
}

void GPUKernelCompiler::set_shader_cache_usage_override(GPUKernelCompiler::ShaderCacheUsageOverride override_usage)
{
	m_shader_cache_force_usage = override_usage;
}

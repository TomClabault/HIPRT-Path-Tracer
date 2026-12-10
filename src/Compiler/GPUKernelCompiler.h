/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef GPU_KERNEL_COMPILER_H
#define GPU_KERNEL_COMPILER_H

#include "Compiler/GPUKernel.h"

#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <condition_variable>

class GPUKernelCompiler
{
public:
	enum ShaderCacheUsageOverride
	{
		FORCE_SHADER_CACHE_DEFAULT,
		FORCE_SHADER_CACHE_OFF,
		FORCE_SHADER_CACHE_ON,
	};

	oroFunction_t compile_kernel(GPUKernel& kernel,
								 const GPUKernelCompilerOptions& kernel_compiler_options,
								 std::shared_ptr<HIPRTOrochiCtx> hiprt_orochi_ctx,
								 hiprtFuncNameSet* function_name_sets,
								 int num_geom_types,
								 int num_ray_types,
								 bool use_cache,
								 const std::string& additional_cache_key,
								 bool silent			 = false,
								 oroModule_t* module_out = nullptr);

	/**
	 * Largest shared BVH traversal stack, in 4-byte entries per thread, that the LDS of a workgroup can hold without lowering the number of
	 * waves per SIMD that the register count of the kernel allows.
	 *
	 * 'compiled_shared_bytes' is the static shared memory of the compiled kernel, which includes the stack of 'compiled_stack_size' entries
	 * that it was compiled with: the difference is the shared memory that the kernel needs besides the stack. Returns 'compiled_stack_size'
	 * when the kernel declares less shared memory than that stack, which means that it does not use the traversal stack at all.
	 *
	 * The occupancy of a kernel is limited by whichever of its registers and its shared memory allows the fewest waves, so the stack is free
	 * up to the point where its workgroup crosses an LDS granule that costs a wave. Sizing it here instead of per kernel in the render passes
	 * keeps it correct when an edit to a kernel changes its register count or its other shared memory
	 */
	static int compute_automatic_shared_stack_size(int compiled_register_count, int compiled_shared_bytes, int compiled_stack_size, int workgroup_thread_count);

	/**
	 * Takes an include name ("Device/includes/MyInclude.h" for example) and a list of include directories.
	 * If the given include can be found in one the given include directories, the concatenation of the
	 * include directory with the include name is returned
	 *
	 * If it cannot be found, the empty string is returned
	 */
	std::string find_in_include_directories(const std::string& include_name, const std::vector<std::string>& include_directories);

	/**
	 * Reads the given file (include_file_path) and fills the 'output_includes' parameters with the includes (#include "XXX" pr #include <XXX>)
	 * used by that file.
	 *
	 * Only includes that can be found in the given 'include_directories' will be added to the output parameter, others will be
	 * ignored.
	 */
	void read_includes_of_file(const std::string& include_file_path,
							   const std::vector<std::string>& include_directories,
							   std::unordered_set<std::string>& output_includes);

	/**
	 * Returns the includes of the given file that can be found in 'GPUKernel::COMMON_ADDITIONAL_KERNEL_INCLUDE_DIRS', in the
	 * iteration order of the set that 'read_includes_of_file()' fills for that file.
	 *
	 * The file is only read the first time its includes are asked for and after each modification of the file: all the kernels
	 * compiled at startup walk mostly the same headers, which are then read once for all of them.
	 *
	 * 'file_modification_time' is set to the last modification time of the file, as a string.
	 *
	 * Throws std::filesystem::filesystem_error if the modification time of the file cannot be read
	 */
	std::vector<std::string> get_includes_of_file(const std::string& filepath, std::string& file_modification_time);

	/**
	 * Returns a list of the option macro used in the given file.
	 * "Used" means that the option macro is used in #if, #ifdef or equivalent directives
	 *
	 * 'file_modification_time' is the last modification time of the file, as returned by 'get_includes_of_file()'.
	 * The file is only read again if that modification time differs from the one of the last read
	 */
	std::unordered_set<std::string> read_option_macro_of_file(const std::string& filepath, const std::string& file_modification_time);

	/**
	 * Returns a string that consists of the concatenation of the include dependencies of the given kernel.
	 * For example, if the given kernel has includes "Include1.h" and "Include2.h" and that Include2.h itself
	 contains "Include3.h", the returned string will be the concatenation of the last modification time
	 (on the hard drive) of these 3 files, which may look something like this:
	 *
	 * "133378594621" + "13334848655" + "1331849841" = "133378594621133348486551331849841".
	 *
	 * Note that the timestamps are "time since epoch" so that's why they're pretty unintelligible.
	 *
	 * The returned string, so-called "additional cache key", can be used to determine whether or not a GPU
	 * shader needs to be recompiled or not by passing it to the HIPRT compiler which will take it into account
	 * into the hash used to determine whether a file is up to date or not.
	 *
	 * Note that only includes that can be found in the additional include directories of the given kernel
	 * (the parameter of this function) are going to be considered for the concatenation of time stamps. Includes
	 * that cannot be found in the kernel's include directories are ignored (this prevents the issue of losing
	 * ourselves in the parsing of stdlib headers for example. stdlib headers will be ignored since they are not
	 * [probably] in the include directories of the kernel).
	 */
	std::string get_additional_cache_key(GPUKernel& kernel);

	/**
	 * Returns a list of the option macro names used by the given kernel.
	 *
	 * For example, this function will return {"DirectLightNEEEstimator", "EnvmapSamplingStrategy"}
	 * if the given kernel uses this two macros (if the kernel has some "#if == DirectLightNEEEstimator", "#ifdef DirectLightNEEEstimator"
	 * directives or similar in its code)
	 */
	std::set<std::string> get_option_macros_used_by_kernel(const GPUKernel& kernel);

	/**
	 * For background kernel precompilation, threads compiling kernels actually open the kernel
	 * files on the disk to read the macros used by the kernels.
	 *
	 * If the application is closed while these files are being opened, this can SEGFAULT.
	 *
	 * This function blocks the calling thread until all threads have parsed the kernel files and
	 * thus avoids a crash.
	 *
	 * This function is mostly called when exiting the Renderwindow
	 */
	void wait_compiler_file_operations();

	/**
	 * Possible values for `override_usage`:
	 *
	 *	- GPUKernelCompiler::ShaderCacheUsageOverride::FORCE_SHADER_CACHE_OFF
	 *		--> The shader compiler will be forced *not* to use the shader cache
	 *	- GPUKernelCompiler::ShaderCacheUsageOverride::FORCE_SHADER_CACHE_ON
	 *		--> The shader compiler will be forced to use the shader cache
	 *	- GPUKernelCompiler::ShaderCacheUsageOverride::FORCE_SHADER_CACHE_DEFAULT
	 *		--> The shader compiler will use whatever 'use_cache' parameter is passed to 'GPUKernelCompiler::compile_kernel()'
	 */
	void set_shader_cache_usage_override(ShaderCacheUsageOverride override_usage);

	ShaderCacheUsageOverride get_shader_cache_usage_override() const;

private:
	/**
	 * One compilation of the kernel. 'forced_shared_stack_size' overrides the shared BVH traversal stack size of the options of the kernel
	 * when it is greater than 0, and the registers and static shared memory of the compiled kernel are reported through the out parameters so
	 * that the automatic stack size can be derived from them
	 */
	oroFunction_t compile_kernel_once(GPUKernel& kernel,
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
									  int* out_compiled_shared_bytes);

	struct FileIncludesCacheEntry
	{
		// Last modification time of the file when its includes were read
		std::string modification_time;
		// Includes of the file, see 'get_includes_of_file()'
		std::vector<std::string> includes;
	};

	static void enable_compilation_warnings(std::shared_ptr<HIPRTOrochiCtx> hiprt_orochi_ctx, std::vector<std::string>& compiler_options);

	// Cache that maps a filepath to the includes of that file, used by the include graph walks of all the kernels
	std::unordered_map<std::string, FileIncludesCacheEntry> m_filepath_to_includes_cache;

	// Cache that maps a filepath to the option macros that it contains.
	// This saves us having to reparse the file to find the options macros
	// if the file was already parsed for another kernel by this GPUKernelCompiler
	std::unordered_map<std::string, std::unordered_set<std::string>> m_filepath_to_option_macros_cache;
	// Maps filepath to the last modification time of the file pointed by the filepath.
	// Useful to invalidate the cache if the file was modified (meaning that the option
	// macros used by that file may have changed so we have to reparse the file)
	std::unordered_map<std::string, std::string> m_filepath_to_options_macros_cache_timestamp;

	// Because this GPUKernelCompiler may be used by multiple threads at the same time,
	// we may use that mutex sometimes to protect from race conditions
	std::mutex m_option_macro_cache_mutex;
	std::mutex m_compile_mutex;

	// The cache mutexes are held while a file is read so that not too many threads
	// read kernel files at the same time: this can cause a "Too many files open" error.
	// A header included by many kernels compiled at the same time is also read only once
	std::mutex m_includes_cache_mutex;
	std::condition_variable m_read_macros_cv;

	// Counters for logging the progress of background kernel precompilation
	// These variables are also used for making sure that all threads have completed
	// their IO operations before exiting the app
	std::atomic<int> m_precompiled_kernels_parsing_started	 = 0;
	std::atomic<int> m_precompiled_kernels_parsing_ended	 = 0;
	std::atomic<int> m_additional_cache_key_started			 = 0;
	std::atomic<int> m_additional_cache_key_ended			 = 0;
	std::atomic<int> m_precompiled_kernels_compilation_ended = 0;

	ShaderCacheUsageOverride m_shader_cache_force_usage = ShaderCacheUsageOverride::FORCE_SHADER_CACHE_DEFAULT;
};

#endif // #ifndef GPU_KERNEL_COMPILER_H

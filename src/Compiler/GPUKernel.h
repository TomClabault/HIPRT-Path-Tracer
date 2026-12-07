/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef GPU_KERNEL_H
#define GPU_KERNEL_H

#include "Compiler/GPUKernelCompilerOptions.h"
#include "HIPRT-Orochi/HIPRTOrochiCtx.h"

#include <atomic>
#include <hiprt/hiprt.h>
#include <memory>
#include <Orochi/Orochi.h>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class GPUKernel
{
public:
	static const std::vector<std::string> COMMON_ADDITIONAL_KERNEL_INCLUDE_DIRS;

	GPUKernel();
	GPUKernel(const std::string& kernel_name);
	GPUKernel(const std::string& kernel_file_path, const std::string& kernel_function_name);

	std::string get_kernel_name() const;
	std::string get_kernel_file_path() const;
	std::string get_kernel_function_name() const;

	void set_kernel_name(const std::string& kernel_name);
	void set_kernel_file_path(const std::string& kernel_file_path);
	void set_kernel_function_name(const std::string& kernel_function_name);

	void compile(std::shared_ptr<HIPRTOrochiCtx> hiprt_ctx, std::vector<hiprtFuncNameSet> func_name_sets = {}, bool use_cache = true, bool silent = true);

	/**
	 * Writes 'data' into the module global 'global_name' of this kernel, ordered on 'stream' after the work already launched on it.
	 *
	 * 'data' should be pinned host memory (the host pinned pointer of an OrochiBuffer): the copy kernel compiled by compile_module_global_copy_kernel()
	 * then writes it on the compute queue. Other host memory falls back to a host to device copy on the copy engine, which makes the host wait for the
	 * GPU twice per upload.
	 *
	 * The copy reads 'data' when it runs on the GPU, not during this call: 'data' must stay unmodified until the work launched on 'stream' up to this
	 * call has completed
	 */
	void upload_to_module_global(const char* global_name, const void* data, size_t data_size, oroStream_t stream);

	/**
	 * Compiles the kernel that upload_to_module_global() launches to write the uploaded data into module globals on the compute queue. Uploads made
	 * before this call, or after a failed compilation, use a host to device copy
	 */
	static void compile_module_global_copy_kernel(std::shared_ptr<HIPRTOrochiCtx> hiprt_ctx);

	/**
	 * @param res_x The total number of elements to launch on the X axis. Should not be pre-divided by tile_size_x or anything
	 * Same for res_y
	 */
	void launch_synchronous(int block_size_x, int block_size_y, int nb_threads_x, int nb_threads_y, void** launch_args, float* execution_time_out = nullptr);

	/**
	 * @param block_size_x The number of threads per block on the X axis
	 * @param block_size_y The number of threads per block on the Y axis
	 *
	 * @param nb_threads_x The total number of elements to launch on the X axis. Should not be pre-divided by block_size_x or anything
	 * @param nb_threads_y The total number of elements to launch on the Y axis. Should not be pre-divided by block_size_y or anything
	 */
	void launch_asynchronous(int block_size_x, int block_size_y, int nb_threads_x, int nb_threads_y, void** launch_args, oroStream_t stream);

	/**
	 * @param block_size_x The number of threads per block on the X axis
	 * @param block_size_y The number of threads per block on the Y axis
	 * @param block_size_z The number of threads per block on the Z axis
	 *
	 * @param nb_threads_x The total number of elements to launch on the X axis. Should not be pre-divided by block_size_x or anything
	 * @param nb_threads_y The total number of elements to launch on the Y axis. Should not be pre-divided by block_size_y or anything
	 * @param nb_threads_z The total number of elements to launch on the Z axis. Should not be pre-divided by block_size_z or anything
	 */
	void launch_asynchronous_3D(
		int block_size_x, int block_size_y, int block_size_z, int nb_threads_x, int nb_threads_y, int nb_threads_z, void** launch_args, oroStream_t stream);

	/**
	 * @param block_count_x The number of blocks to launch on the X axis of the grid
	 * @param block_count_y The number of blocks to launch on the Y axis of the grid
	 * @param block_count_z The number of blocks to launch on the Z axis of the grid
	 *
	 * @param block_size_x The number of threads per block on the X axis
	 * @param block_size_y The number of threads per block on the Y axis
	 * @param block_size_z The number of threads per block on the Z axis
	 *
	 * @param launch_args The arguments to pass to the kernel. This should be an array of pointers to the arguments, in the same order as the kernel function
	 * parameters
	 * @stream The stream to launch the kernel on. Can be 0 for the default stream
	 */
	void launch_asynchronous_3D_block_count(
		int block_count_x, int block_count_y, int block_count_z, int block_size_x, int block_size_y, int block_size_z, void** launch_args, oroStream_t stream);

	/**
	 * Sets an additional macro that will be passed to the GPU compiler when compiling this kernel
	 */
	void add_additional_macro_for_compilation(const std::string& name, int value);

	/**
	 * Returns a vector of strings of the form { -DMacroName=value, ... } from all the additional
	 * macros that were added to this kernel by calling 'add_additional_macro_for_compilation()'
	 */
	std::vector<std::string> get_additional_compiler_macros() const;

	/**
	 * Reads the kernel file and all of its includes to find what option macros this kernel uses.
	 *
	 * Calling this function update the m_used_option_macros member attribute.
	 */
	void parse_option_macros_used();

	/**
	 * Given an option macro name ("InteriorStackStrategy", "DirectLightNEEEstimator", "EnvmapSamplingStrategy", ...
	 * for examples. They are all defined in KernelOptions.h), returns true if the kernel uses that option macro.
	 * False otherwise.
	 *
	 * The kernel "uses" that macro if changing the value of that macro and recompiling the kernel
	 * changes the output of the compiler. For example, the camera ray kernel doesn't care about
	 * which direct lighting sampling strategy we're using. It also doesn't care about our envmap
	 * sampling strategy. So we way that the camera ray kernel doesn't use the
	 * "DirectLightNEEEstimator" and "EnvmapSamplingStrategy" options macro
	 */
	bool uses_macro(const std::string& macro_name) const;

	/**
	 * Returns the number of GPU register that this kernel is using. This function
	 * must be called after the kernel has been compiled.
	 * This function may also return 0 if the device doesn't support querrying
	 * the number of registers
	 */
	int get_kernel_attribute(oroFunction_attribute attribute) const;
	static int get_kernel_attribute(oroFunction compiled_kernel, oroFunction_attribute attribute);

	/**
	 * Returns the maximum number of active blocks per multiprocessor for the given block size.
	 * This function must be called after the kernel has
	 * been compiled. The result is cached for
	 * each block size until the kernel is compiled again.
	 */
	int get_max_active_blocks_per_multiprocessor(int block_size);

	/**
	 * Returns the compiler options of this kernel so that they can be modified
	 */
	GPUKernelCompilerOptions& get_kernel_options();
	const GPUKernelCompilerOptions& get_kernel_options() const;

	/**
	 * Synchronizes the value of the options of this kernel with the values of the macros of 'other_options'.
	 * This means that if the value of the macro "MY_MACRO" is modified in 'other_options', the value of 'MY_MACRO'
	 * will also be modified in this kernel options.
	 *
	 * Macros that are in the 'options_excluded" set will not be synchronized.
	 *
	 * Macros that are present in 'other_options' but that are not present in this kernel's option
	 * will be added to this kernel and their vlaue will be synchronized with 'other_options'
	 *
	 * This function can be useful if you want to have a global set of macros shared by multiple kernels.
	 * You can thus synchronize all your kernel with that global set of macros and when it is modified,
	 * all the kernels will use the new values.
	 */
	void synchronize_options_with(std::shared_ptr<GPUKernelCompilerOptions> other_options, const std::unordered_set<std::string>& options_excluded = {});

	/**
	 * Returns the total time taken by all executions of this kernel since the previous call in milliseconds.
	 */
	float compute_execution_time_and_reset_execution_count();
	float get_last_execution_time() const;

	/**
	 * Structure used to pass data to the compute_elapsed_time_callback that computes the
	 * elapsed time between the start and end events of this structure and stores the elapsed
	 * time in 'elapsed_time_out'
	 */
	struct ComputeElapsedTimeCallbackData
	{
		// Start and end events to compute the elapsed time between
		oroEvent_t start, end;

		// The elapsed time will be stored in here in milliseconds
		float* elapsed_time_out;

		// Needed to set the CUDA/HIP context as current to be able to call
		// CUDA/HIP functions from the callback
		HIPRTOrochiCtx* hiprt_orochi_ctx;
	};

	bool has_been_compiled() const;

	bool is_precompiled() const;
	void set_precompiled(bool precompiled);

	bool is_measuring_execution_time() const;
	void set_measure_execution_time(bool measure_execution_time);

	/**
	 * Global switch of the execution time measurement of the asynchronous launches of every kernel, on top of the switch of each kernel. The UI turns
	 * it on while its performance metrics panel is open: the two events recorded around every launch cost GPU time even when no one reads the times.
	 *
	 * Can be called from another thread than the one launching the kernels
	 */
	static bool is_measuring_execution_times_globally();
	static void set_measure_execution_times_globally(bool measure_execution_times);

private:
	struct ModuleGlobal
	{
		oroDeviceptr_t device_pointer;
		size_t size;
	};

	void launch(int tile_size_x, int tile_size_y, int res_x, int res_y, void** launch_args, oroStream_t stream);
	void launch_3D_block_size(int block_size_x, int block_size_y, int block_size_z, int res_x, int res_y, int res_z, void** launch_args, oroStream_t stream);
	void record_execution_start(oroStream_t stream);
	void record_execution_stop(oroStream_t stream);

	/**
	 * Launches m_module_global_copy_kernel on 'stream' to copy 'host_pinned_data' into 'module_global'. Returns false without launching anything if
	 * the copy kernel is not compiled, if 'host_pinned_data' is not pinned host memory or if one of the two addresses is not 4-byte aligned
	 */
	static bool launch_module_global_copy(const ModuleGlobal& module_global, const void* host_pinned_data, oroStream_t stream);

	// Custom name for the kernel
	std::string m_name = "";
	// Kernel file path
	std::string m_kernel_file_path = "";
	// Name of the __global__ function entry point of the kernel
	std::string m_kernel_function_name = "";

	// GPU event pairs used to time every execution of this kernel during a frame.
	std::vector<oroEvent_t> m_execution_start_events;
	std::vector<oroEvent_t> m_execution_stop_events;
	std::size_t m_recorded_execution_event_count = 0;
	float m_last_execution_time					 = 0.0f;
	// If true, the execution time of this kernel will be measured with CUDA/HIP events and returned by compute_execution_time_and_reset_execution_count() and
	// get_last_execution_time().
	// If false, the execution time returned by these functions will be 0.0f.
	//
	// Launching CUDA events can have non negligible overhead, so for some very fast kernels, it can be better to disable the execution time measurement to
	// avoid that overhead.
	bool m_measure_execution_time = true;
	// See set_measure_execution_times_globally(). Written by the UI thread, read by the thread that launches the kernels
	static std::atomic<bool> m_measure_execution_times_globally;
	// Writes the data of upload_to_module_global() into the module globals on the compute queue, see compile_module_global_copy_kernel()
	static std::shared_ptr<GPUKernel> m_module_global_copy_kernel;

	// Whether or not the macros used by this kernel have been modified recently.
	// Only adding new macros / removing macros invalidate the macros.
	// Changing the values of macros doesn't invalidate the macros.
	// This variable is used to determine whether or not we need to parse the kernel
	// source file to collect the macro actually used during the compilation of the kernel
	bool m_option_macro_invalidated = true;

	// Which option macros (as defined in KernelOptions.h) the kernel uses.
	//
	// See uses_macro() for some examples of what "use" means.
	std::set<std::string> m_used_option_macros;

	// An additional map of macros to pass to the compiler for this kernel and their values.
	//
	// Example: { "SomeKernelSpecificOption", 1 }
	std::map<std::string, int> m_additional_compilation_macros;

	// Options/macros used by the compiler when compiling this kernel
	GPUKernelCompilerOptions m_compiler_options;

	oroFunction m_kernel_function = nullptr;
	oroModule_t m_kernel_module	  = nullptr;
	std::unordered_map<int, int> m_max_active_blocks_per_multiprocessor_cache;
	std::unordered_map<std::string, ModuleGlobal> m_module_globals_cache;

	// If true, this means that this kernel is only used for precompilation and will be
	// discarded after it's been compiled
	// This is used in the GPUKernelCompiler to determine whether or not we should increment
	// the counter of the ImGuiLoggerLine that counts how many kernels have been precompiled
	// so far
	bool m_is_precompiled_kernel = false;
};

#endif // #ifndef GPU_KERNEL_H

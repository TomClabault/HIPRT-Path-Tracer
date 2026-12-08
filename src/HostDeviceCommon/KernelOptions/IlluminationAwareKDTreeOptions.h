/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_COMMON_ILLUMINATION_AWARE_KD_TREE_OPTIONS_H
#define HOST_DEVICE_COMMON_ILLUMINATION_AWARE_KD_TREE_OPTIONS_H

#include "HostDeviceCommon/KernelOptions/Common.h"

#define ILLUMINATION_AWARE_KD_TREE_DEBUG_MODE_NO_DEBUG							 0
#define ILLUMINATION_AWARE_KD_TREE_DEBUG_MODE_KD_TREE_LEAF_SOLID				 1
#define ILLUMINATION_AWARE_KD_TREE_DEBUG_MODE_KD_TREE_LEAF_OUTLINE				 2
#define ILLUMINATION_AWARE_KD_TREE_DEBUG_MODE_KD_TREE_LEAF_OUTLINE_AND_LOOKAHEAD 3

#define ILLUMINATION_AWARE_KD_TREE_DEFAULT_SPP_LIMIT					 64
#define ILLUMINATION_AWARE_KD_TREE_DEFAULT_SPP_LIMIT_LEARNING_TO_CLUSTER 8

/**
 * Returns whether the given direct-lighting options use learning to cluster.
 *
 * The arguments may be runtime compiler-option
 * values on the host or compile-time kernel option macros on the device.
 */
#define ILLUMINATION_AWARE_KD_TREE_IS_LEARNING_TO_CLUSTER(nee_estimator, sampling_strategy)                                                                    \
	((sampling_strategy) == LSS_BASE_LIGHT_TREE_SG && DIRECT_LIGHT_NEE_IS_LEARNING_TO_CLUSTER(nee_estimator))

/**
 * Returns whether the given direct-lighting options use the illumination-aware KD-tree.
 *
 * The arguments may be runtime compiler-option values on the
 * host or compile-time kernel option macros on the device.
 */
#define ILLUMINATION_AWARE_KD_TREE_IS_ENABLED(nee_estimator, sampling_strategy)                                                                                \
	ILLUMINATION_AWARE_KD_TREE_IS_LEARNING_TO_CLUSTER(nee_estimator, sampling_strategy)

/**
 * Options are defined in a #ifndef __KERNELCC__ block because the GPU compiler
 * receives their values through -D compiler options.
 */
#ifndef __KERNELCC__

/**
 * Maximum depth of physical lookahead nodes created below a guiding cell.
 */
#define IlluminationAwareKDTreeMaximumLookaheadLevelCount 5

/**
 * Debug view for the illumination-aware KD-tree.
 */
#define IlluminationAwareKDTreeDebugMode ILLUMINATION_AWARE_KD_TREE_DEBUG_MODE_NO_DEBUG

/**
 * Whether a kernel can append the training samples of the illumination-aware KD-tree and of learning to cluster.
 *
 * KERNEL_OPTION_FALSE compiles the appends out of the kernel. A kernel that keeps the appends and skips them at runtime once no pass reads the
 * training samples still keeps their loads, stores and registers: the kernels that append training samples can have a second variant
 * compiled with KERNEL_OPTION_FALSE, launched after the training has ended
 */
#define IlluminationAwareKDTreeTrainingSampleAppends KERNEL_OPTION_TRUE

#endif // #ifndef __KERNELCC__

#endif // #ifndef HOST_DEVICE_COMMON_ILLUMINATION_AWARE_KD_TREE_OPTIONS_H

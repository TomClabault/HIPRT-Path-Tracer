/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_KERNELS_ILLUMINATION_AWARE_KD_TREE_REPLAY_STATISTICS_H
#define DEVICE_KERNELS_ILLUMINATION_AWARE_KD_TREE_REPLAY_STATISTICS_H

#include "Device/includes/FixIntellisense.h"
#include "Device/includes/IlluminationAwareKDTree/IlluminationAwareKDTreeDevice.h"
#include "Device/includes/IlluminationAwareKDTree/ReplayLightClusterTrainingSamples.h"
#include "Device/includes/LightSampling/LightTree/LightTreeSGDevice.h"

#ifndef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline IlluminationAwareKDTree_LearningToClusterReplayStatistics(IlluminationAwareKDTreeDevice kd_tree, LightTreeSGDevice light_tree_sg, int x)
#else  // #ifndef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
IlluminationAwareKDTree_LearningToClusterReplayStatistics(IlluminationAwareKDTreeDevice kd_tree, LightTreeSGDevice light_tree_sg)
#endif // #ifndef __KERNELCC__
{
#ifdef __KERNELCC__
	unsigned int sample_index = blockIdx.x * blockDim.x + threadIdx.x;
#else  // #ifdef __KERNELCC__
	unsigned int sample_index = static_cast<unsigned int>(x);
#endif // #ifdef __KERNELCC__

	unsigned int sample_count = kd_tree.learning_to_cluster.get_stored_training_sample_count();
	if (sample_index >= sample_count)
		return;

	const IlluminationAwareKDTreeLearningToClusterTrainingSample& sample				   = kd_tree.learning_to_cluster.training_samples[sample_index];
	unsigned int invalid_lightcut_index													   = IlluminationAwareKDTreeNode::INVALID_LIGHTCUT_INDEX;
	unsigned int invalid_lightcut_slot													   = IlluminationAwareKDTreeNode::INVALID_NODE_INDEX;
	kd_tree.learning_to_cluster.training_samples_soa.replayed_lightcut_slots[sample_index] = invalid_lightcut_slot;

	// The lightcut index was resolved by InitializeShadingContexts and remains valid while refinement changes the cut contents.
	unsigned int lightcut_index = kd_tree.learning_to_cluster.training_samples_soa.replayed_lightcut_indices[sample_index];
	unsigned int lightcut_count = *kd_tree.learning_to_cluster.lightcut_count;

	if (lightcut_index == invalid_lightcut_index || lightcut_index >= lightcut_count || lightcut_index >= kd_tree.learning_to_cluster.lightcut_capacity)
		return;

	IlluminationAwareKDTreeLightClusteringData& lightcut_data = kd_tree.learning_to_cluster.lightcut_data[lightcut_index];
	if (!lightcut_data.Q0_initialized)
		return;

	int lightcut_slot = find_replayed_light_cluster_slot(kd_tree, light_tree_sg, lightcut_index, sample);
	if (lightcut_slot < 0)
		return;

	kd_tree.learning_to_cluster.training_samples_soa.replayed_lightcut_slots[sample_index] = static_cast<unsigned int>(lightcut_slot);
	unsigned int offset = kd_tree.learning_to_cluster.get_light_cluster_offset(lightcut_index, static_cast<unsigned int>(lightcut_slot));
	float observation	= sample.variance_observation;

	// All the training samples of a lightcut add to the few slots of that lightcut: the native float atomic add keeps that contention cheap
	hippt::atomic_fetch_add_device_memory(kd_tree.learning_to_cluster.lightcut_batch_statistics.contribution_sum + offset, observation);
	hippt::atomic_fetch_add_device_memory(kd_tree.learning_to_cluster.lightcut_batch_statistics.squared_contribution_sum + offset, observation * observation);
	hippt::atomic_fetch_add(kd_tree.learning_to_cluster.lightcut_batch_statistics.selected_count + offset, 1u);
	hippt::atomic_fetch_add(kd_tree.learning_to_cluster.lightcut_sample_counts + lightcut_index, 1u);
}

#endif // #ifndef DEVICE_KERNELS_ILLUMINATION_AWARE_KD_TREE_REPLAY_STATISTICS_H

/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_INCLUDES_LIGHT_TREE_SG_DEVICE_H
#define DEVICE_INCLUDES_LIGHT_TREE_SG_DEVICE_H

#include "Device/includes/LightSampling/LightTree/SphericalGaussianUtils.h"
#include "Device/includes/PathGuiding/VMF.h"
#include "HostDeviceCommon/Packing.h"
#include "HostDeviceCommon/Color.h"
#include "HostDeviceCommon/LightTreeSGSettings.h"
#include "Renderer/LightTree/LightTreeATSConstants.h"

/**
 * Node of the SG light tree: everything that the SG importance of a node and a descent of the light tree read, in 64 bytes that load with
 * four 16-byte loads.
 *
 * The statistics of the emitters of a node that only the splitting heuristics read are in LightTreeSGNodeEnergyStatisticsDevice, in a
 * separate array: in the node, they would make the loads of every node of every descent larger
 *
 * The two axes are 32-bit octahedral encodings and the bounds are 16-bit offsets from 'spatial_mean'. The light tree builder
 * (LightTreeSGBuilder::compute_device_data()) widens the orientation cone by the encoding error of its axis and rounds the bounds outward:
 * the decoded cone and box contain the emitters of the node, so light_tree_sg_node_rejected() never rejects a node that can contribute.
 * Sampling and PDF evaluation read the same decoded values
 */
struct alignas(16) LightTreeSGNodeDevice
{
	// Quantization levels of the bounds offsets on each side of 'spatial_mean', over 'support_radius'. Two levels below the 32767 of a 16-bit
	// signed integer: the builder rounds each offset outward and then moves it one more level outward, which reaches 32767 for a bound at
	// 'support_radius'
	static constexpr float BOUNDS_OFFSET_QUANTIZATION_LEVELS = 32765.0f;

	HIPRT_DEVICE float get_total_power() const
	{
		// total_power stores the SG amplitude used during importance evaluation. Undo its baked-in normalization when an actual conserved power is needed.
		return total_power * SG_integral(vmf_sharpness);
	}

	HIPRT_DEVICE float3_t get_vmf_axis() const
	{
		return packed_vmf_axis.unpack();
	}

	HIPRT_DEVICE float3_t get_orientation_axis() const
	{
		return packed_orientation_axis.unpack();
	}

	/**
	 * sin(theta_o), theta_o in [0, pi]. (1 - c) * (1 + c) rather than 1 - c * c: for a narrow cone, c is close to 1 and 1 - c is exact where
	 * 1 - c * c loses most of its bits
	 */
	HIPRT_DEVICE float get_sin_theta_o() const
	{
		return hippt::sqrt(hippt::max(0.0f, (1.0f - cos_theta_o) * (1.0f + cos_theta_o)));
	}

	HIPRT_DEVICE float3_t get_bounds_min() const
	{
		float3_t offsets = make_float3(unpack_min_bounds_offset(packed_bounds_offsets_x), unpack_min_bounds_offset(packed_bounds_offsets_y),
									   unpack_min_bounds_offset(packed_bounds_offsets_z));

		return spatial_mean + offsets * (support_radius * (1.0f / BOUNDS_OFFSET_QUANTIZATION_LEVELS));
	}

	HIPRT_DEVICE float3_t get_bounds_max() const
	{
		float3_t offsets = make_float3(unpack_max_bounds_offset(packed_bounds_offsets_x), unpack_max_bounds_offset(packed_bounds_offsets_y),
									   unpack_max_bounds_offset(packed_bounds_offsets_z));

		return spatial_mean + offsets * (support_radius * (1.0f / BOUNDS_OFFSET_QUANTIZATION_LEVELS));
	}

	/**
	 * The min side of a packed bounds offset pair, in quantization levels: the low 16 bits, as a signed integer
	 */
	HIPRT_DEVICE static float unpack_min_bounds_offset(unsigned int packed_bounds_offsets)
	{
		// The left shift puts the sign bit of the low 16 bits in bit 31 so that the arithmetic right shift sign-extends it
		return static_cast<float>(static_cast<int>(packed_bounds_offsets << 16) >> 16);
	}

	/**
	 * The max side of a packed bounds offset pair, in quantization levels: the high 16 bits, as a signed integer
	 */
	HIPRT_DEVICE static float unpack_max_bounds_offset(unsigned int packed_bounds_offsets)
	{
		return static_cast<float>(static_cast<int>(packed_bounds_offsets) >> 16);
	}

	// Power-weighted mean of the positions of the emitters of the node
	float3_t spatial_mean = make_float3(0.0f, 0.0f, 0.0f);
	// This contains a baked in division by SG_integral(vmf_sharpness)
	float total_power = 0.0f;

	// Note that this VMF is an "average VMF" fitted over the whole node. Splitting the node into several spatial lobes with one VMF
	// distribution per lobe yielded a bit better quality when I tried but the increased size of the nodes made fetching nodes during traversal
	// more expensive and it wasn't worth it overall.
	//
	// The axis of the VMF is read with get_vmf_axis()
	Octahedral32BitNormal packed_vmf_axis;
	float vmf_sharpness = VMF::INVALID_SHARPNESS;

	// Orientation cone: axis read with get_orientation_axis(), angle theta_o given by its cosine, sin(theta_o) is get_sin_theta_o()
	Octahedral32BitNormal packed_orientation_axis;
	float cos_theta_o = 0.0f;

	// Bounds of the node, read with get_bounds_min() and get_bounds_max(): per axis, the offsets of the two sides from 'spatial_mean' in
	// units of support_radius / BOUNDS_OFFSET_QUANTIZATION_LEVELS, as 16-bit signed integers. The min side is in the low 16 bits and the
	// max side in the high 16 bits.
	//
	// 'support_radius' bounds every offset: the bounds are as precise relative to the size of the node for a small node far from the
	// origin as for a large node at the origin
	unsigned int packed_bounds_offsets_x = 0;
	unsigned int packed_bounds_offsets_y = 0;
	unsigned int packed_bounds_offsets_z = 0;
	float bounding_sphere_radius		 = 0.0f;

	// Power-weighted variance of the positions of the emitters of the node around 'spatial_mean'
	float spatial_variance = 0.0f;
	// Radius of the sphere centered on 'spatial_mean' that contains the bounds of the node: the same as 'bounding_sphere_radius' for an inner
	// node, larger for a leaf, whose bounding sphere only contains the vertices of its triangles
	float support_radius = 0.0f;

	// If triangle count is 0, this contains the left child index
	// If triangle count is > 0, this is the first triangle index in the leaf node
	unsigned int left_child_index_or_first_triangle_index = 0;
	unsigned int triangle_count							  = 0;
};

static_assert(sizeof(LightTreeSGNodeDevice) == 64, "The SG light tree node must stay four 16-byte loads");

/**
 * Statistics of the emitters of a node of the SG light tree, read by the adaptive splitting heuristics
 */
struct LightTreeSGNodeEnergyStatisticsDevice
{
	HIPRT_DEVICE float get_energy_average() const
	{
		// Returns the raw (non-SG-divided) average power, matching the scale of energy_variance
		return energy_average;
	}

	float energy_variance			 = 0.0f;
	float energy_average			 = 0.0f;
	unsigned int total_emitter_count = 0;
};

struct LightTreeSGDevice
{
	// Depth stored in 'node_path_codes' for a node that is too deep for its path to fit in a 32-bit trail
	static constexpr unsigned int INVALID_NODE_PATH_DEPTH = 0xFFFFFFFFu;

	LightTreeSGSettings settings;

	LightTreeSGNodeDevice* nodes = nullptr;
	// One entry per node, same indexing as 'nodes'
	LightTreeSGNodeEnergyStatisticsDevice* node_energy_statistics = nullptr;
	unsigned int* tree_cut_node_indices							  = nullptr;
	unsigned int* second_tree_cut_node_indices					  = nullptr;

	int* indices_array		 = nullptr;
	unsigned int* bit_trails = nullptr;

	// One entry per node: x is the path from the root to the node with the same encoding as 'bit_trails' (bit d set if the path goes to the right
	// child at depth d), y is the depth of the node (0 for the root, INVALID_NODE_PATH_DEPTH if deeper than 32).
	//
	// A triangle is under a node if and only if the first 'depth' bits of its bit trail are the path of the node
	uint2_t* node_path_codes = nullptr;
};

#endif // #ifndef DEVICE_INCLUDES_LIGHT_TREE_SG_DEVICE_H

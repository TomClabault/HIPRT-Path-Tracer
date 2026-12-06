/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "Renderer/LightTree/LightTreeSGBuilder.h"

#include <algorithm>
#include <cmath>

void LightTreeSGBuilder::build_light_tree(const std::vector<int>& emissive_triangles_primitive_indices,
										  const std::vector<float>& triangles_average_emissive_power_luminance,
										  const std::vector<int>& triangle_indices,
										  const std::vector<float3_t>& vertices_positions)
{
	update_ats_builder_options();
	m_light_tree_ats_builder.build_light_tree(emissive_triangles_primitive_indices, triangles_average_emissive_power_luminance, triangle_indices,
											  vertices_positions);

	g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Building SG light tree...");

	auto start = std::chrono::high_resolution_clock::now();
	m_nodes.resize(m_light_tree_ats_builder.get_nodes().size());

	if (m_nodes.empty())
	{
		m_tree_cut_node_indices.clear();
		m_effective_tree_cut_size = 0;
		m_second_tree_cut_node_indices.clear();
		m_effective_second_tree_cut_size = 0;

		return;
	}

	compute_node_spherical_gaussian(0, LightTreeBuilderTrianglesData(emissive_triangles_primitive_indices, triangle_indices, vertices_positions));
	compute_tree_cut(m_tree_cut_node_indices, m_effective_tree_cut_size, m_build_options.tree_cut_size);
	compute_tree_cut(m_second_tree_cut_node_indices, m_effective_second_tree_cut_size, m_second_tree_cut_size);

	auto stop = std::chrono::high_resolution_clock::now();

	g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "SG Light tree construction time: %ldms",
							std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count());
}

void LightTreeSGBuilder::compute_tree_cut(std::vector<unsigned int>& tree_cut_node_indices, unsigned int& effective_tree_cut_size, int tree_cut_size)
{
	const std::vector<LightTreeATSNode>& ats_nodes = m_light_tree_ats_builder.get_nodes();
	tree_cut_node_indices						   = { 0 };

	size_t frontier_node_position = 0;
	while (tree_cut_node_indices.size() < static_cast<size_t>(tree_cut_size) && frontier_node_position < tree_cut_node_indices.size())
	{
		const LightTreeATSNode& ats_node = ats_nodes[tree_cut_node_indices[frontier_node_position]];
		if (ats_node.triangle_count != 0)
		{
			frontier_node_position++;

			continue;
		}

		unsigned int left_child_index  = ats_node.left_child_index;
		unsigned int right_child_index = left_child_index + 1;
		tree_cut_node_indices.erase(tree_cut_node_indices.begin() + frontier_node_position);
		tree_cut_node_indices.push_back(left_child_index);
		tree_cut_node_indices.push_back(right_child_index);
	}

	effective_tree_cut_size = static_cast<unsigned int>(tree_cut_node_indices.size());
	tree_cut_node_indices.resize(static_cast<size_t>(tree_cut_size), 0xFFFFFFFF);
}

void LightTreeSGBuilder::compute_node_spherical_gaussian(unsigned int node_index, const LightTreeBuilderTrianglesData& triangle_data)
{
	const std::vector<LightTreeATSBuilder::PrefetchedTriangle>& prefetched_triangles = m_light_tree_ats_builder.get_prefetched_triangles();
	const std::vector<LightTreeATSNode>& ats_nodes									 = m_light_tree_ats_builder.get_nodes();
	const LightTreeATSNode& ats_node												 = ats_nodes[node_index];

	LightTreeSGNode& sg_node = m_nodes[node_index];
	sg_node.triangle_count	 = ats_node.triangle_count;

	if (ats_node.triangle_count == 0)
		// Inner node
		sg_node.left_child_index = ats_node.left_child_index;
	else
		sg_node.first_triangle_index = ats_node.first_triangle_index;

	if (ats_node.triangle_count == 0)
	{
		// Recurse children if not a leaf

		compute_node_spherical_gaussian(ats_node.left_child_index, triangle_data);
		compute_node_spherical_gaussian(ats_node.left_child_index + 1, triangle_data);

		LightTreeSGNode& left_node	= m_nodes[ats_node.left_child_index];
		LightTreeSGNode& right_node = m_nodes[ats_node.left_child_index + 1];

		if (left_node.total_power == 0.0 && right_node.total_power == 0.0)
		{
			// Both children are empty
			sg_node.total_power = 0.0;

			return;
		}

		sg_node.total_power = left_node.total_power + right_node.total_power;

		float left_weight  = static_cast<float>(left_node.total_power / sg_node.total_power);
		float right_weight = static_cast<float>(right_node.total_power / sg_node.total_power);

		sg_node.orientation_axis = ats_node.orientation_data.axis;
		sg_node.theta_o			 = ats_node.orientation_data.theta_o;
		sg_node.mean_axis		 = left_weight * left_node.mean_axis + right_weight * right_node.mean_axis;
		sg_node.bounds.extend(left_node.bounds);
		sg_node.bounds.extend(right_node.bounds);

		// Power-weighted mean of the children and variance of their union: the variance of each child around its own mean plus the squared
		// distance from that mean to the mean of the parent (an empty child has a power of 0 and does not contribute)
		sg_node.spatial_mean	 = (left_node.total_power * left_node.spatial_mean + right_node.total_power * right_node.spatial_mean) / sg_node.total_power;
		sg_node.spatial_variance = (left_node.total_power * (left_node.spatial_variance + hippt::length2(left_node.spatial_mean - sg_node.spatial_mean)) +
									right_node.total_power * (right_node.spatial_variance + hippt::length2(right_node.spatial_mean - sg_node.spatial_mean))) /
								   sg_node.total_power;

		sg_node.total_emitter_count = left_node.total_emitter_count + right_node.total_emitter_count;

		if (sg_node.total_emitter_count > 0)
		{
			sg_node.energy_average = (left_node.total_emitter_count * left_node.energy_average + right_node.total_emitter_count * right_node.energy_average) /
									 sg_node.total_emitter_count;
			sg_node.energy_variance =
				hippt::max(0.0f, (left_node.total_emitter_count * (left_node.energy_variance + left_node.energy_average * left_node.energy_average) +
								  right_node.total_emitter_count * (right_node.energy_variance + right_node.energy_average * right_node.energy_average)) /
										 sg_node.total_emitter_count -
									 sg_node.energy_average * sg_node.energy_average);
		}

		sg_node.compute_vmf();

		// Computing the bounding sphere of the node from the AABB of the node
		sg_node.bounding_sphere_radius = bounds_sphere_radius(sg_node.bounds, sg_node.get_float_spatial_mean());
	}
	else
	{
		// Leaf node, compute data necessary for building the spherical gaussian
		sg_node.mean_axis	= make_float3(0.0f, 0.0f, 0.0f);
		sg_node.total_power = 0.0;

		double3_t sum_position	 = make_double3(0.0, 0.0, 0.0);
		double sum_second_moment = 0.0;
		double sum_power		 = 0.0;

		double sum_energy			= 0.0;
		double sum_energy_squared	= 0.0;
		unsigned int triangle_count = ats_node.triangle_count;

		for (int i = 0; i < ats_node.triangle_count; i++)
		{
			unsigned int linear_emissive_triangle_index = ats_node.first_triangle_index + i;
			int emissive_triangle_index = m_light_tree_ats_builder.bvh_triangle_index_to_emissive_triangle_index(linear_emissive_triangle_index);
			const LightTreeATSBuilder::PrefetchedTriangle& triangle = prefetched_triangles[emissive_triangle_index];

			float3_t p0 = triangle_data.vertices_positions
							  [triangle_data.triangle_vertex_indices[triangle_data.emissive_triangles_primitive_indices[emissive_triangle_index] * 3 + 0]];
			float3_t p1 = triangle_data.vertices_positions
							  [triangle_data.triangle_vertex_indices[triangle_data.emissive_triangles_primitive_indices[emissive_triangle_index] * 3 + 1]];
			float3_t p2 = triangle_data.vertices_positions
							  [triangle_data.triangle_vertex_indices[triangle_data.emissive_triangles_primitive_indices[emissive_triangle_index] * 3 + 2]];

			float3_t e1 = p1 - p0;
			float3_t e2 = p2 - p0;
			const float3_t triangle_variance_diag =
				make_float3((e1.x * e1.x + e2.x * e2.x - e1.x * e2.x) / 18.0f, (e1.y * e1.y + e2.y * e2.y - e1.y * e2.y) / 18.0f,
							(e1.z * e1.z + e2.z * e2.z - e1.z * e2.z) / 18.0f);
			const double centroid_squared = static_cast<double>(triangle.centroid.x) * triangle.centroid.x +
											static_cast<double>(triangle.centroid.y) * triangle.centroid.y +
											static_cast<double>(triangle.centroid.z) * triangle.centroid.z;
			const double triangle_intrinsic_variance = triangle_variance_diag.x + triangle_variance_diag.y + triangle_variance_diag.z;
			sum_second_moment += (centroid_squared + triangle_intrinsic_variance) * triangle.power;

			// 0.5f * triangle normal from the paper
			sg_node.mean_axis += 0.5f * triangle.normal * triangle.power;
			sum_power += triangle.power;

			sum_position += make_double3(static_cast<double>(triangle.centroid.x) * triangle.power, static_cast<double>(triangle.centroid.y) * triangle.power,
										 static_cast<double>(triangle.centroid.z) * triangle.power);

			sum_energy += triangle.power;
			sum_energy_squared += hippt::square(triangle.power);
		}

		sg_node.total_emitter_count = triangle_count;

		if (triangle_count == 0)

			return;
		else if (sum_power <= 0.0)

			return;

		double3_t mean_position = sum_position / sum_power;
		double mean_squared		= hippt::dot(mean_position, mean_position);
		double variance			= std::max(0.0, sum_second_moment / sum_power - mean_squared);

		sg_node.energy_average	= sum_energy / triangle_count;
		sg_node.energy_variance = hippt::max(0.0f, static_cast<float>(sum_energy_squared / triangle_count - hippt::square(sum_energy / triangle_count)));
		sg_node.total_power		= sum_power;
		sg_node.mean_axis /= static_cast<float>(sum_power);
		sg_node.spatial_mean	 = mean_position;
		sg_node.spatial_variance = variance;
		float3_t spatial_mean	 = sg_node.get_float_spatial_mean();

		float bounding_sphere_radius = 0.0f;

		for (int i = 0; i < ats_node.triangle_count; i++)
		{
			unsigned int linear_emissive_triangle_index = ats_node.first_triangle_index + i;
			int emissive_triangle_index = m_light_tree_ats_builder.bvh_triangle_index_to_emissive_triangle_index(linear_emissive_triangle_index);
			const LightTreeATSBuilder::PrefetchedTriangle& triangle = prefetched_triangles[emissive_triangle_index];

			float3_t p0 = triangle_data.vertices_positions
							  [triangle_data.triangle_vertex_indices[triangle_data.emissive_triangles_primitive_indices[emissive_triangle_index] * 3 + 0]];
			float3_t p1 = triangle_data.vertices_positions
							  [triangle_data.triangle_vertex_indices[triangle_data.emissive_triangles_primitive_indices[emissive_triangle_index] * 3 + 1]];
			float3_t p2 = triangle_data.vertices_positions
							  [triangle_data.triangle_vertex_indices[triangle_data.emissive_triangles_primitive_indices[emissive_triangle_index] * 3 + 2]];

			sg_node.bounds.extend(p0);
			sg_node.bounds.extend(p1);
			sg_node.bounds.extend(p2);

			bounding_sphere_radius =
				hippt::max(bounding_sphere_radius,
						   hippt::max(hippt::max(hippt::length(spatial_mean - p0), hippt::length(spatial_mean - p1)), hippt::length(spatial_mean - p2)));
		}

		// Computes vMF parameters with the mean axis (normalized by the function)
		sg_node.compute_vmf();
		sg_node.triangle_count		   = triangle_count;
		sg_node.first_triangle_index   = ats_node.first_triangle_index;
		sg_node.bounding_sphere_radius = bounding_sphere_radius;
		sg_node.orientation_axis	   = ats_node.orientation_data.axis;
		sg_node.theta_o				   = ats_node.orientation_data.theta_o;
	}
}

float LightTreeSGBuilder::bounds_sphere_radius(const AABB& bounds, float3_t center)
{
	float radius_squared = 0.0f;

	for (int corner_index = 0; corner_index < 8; ++corner_index)
	{
		const float3_t corner = make_float3((corner_index & 1) ? bounds.mini.x : bounds.maxi.x, (corner_index & 2) ? bounds.mini.y : bounds.maxi.y,
											(corner_index & 4) ? bounds.mini.z : bounds.maxi.z);

		radius_squared = hippt::max(radius_squared, hippt::length2(corner - center));
	}

	return hippt::sqrt(radius_squared);
}

void LightTreeSGBuilder::set_device_node_orientation_cone(LightTreeSGNodeDevice& device_node, float3_t orientation_axis, float theta_o)
{
	double pi = 3.14159265358979323846;
	double widened_theta_o;

	if (orientation_axis.x == LIGHT_TREE_ATS_NODE_UNINITIALIZED_AXIS || hippt::length(orientation_axis) < 0.5f)
	{
		// No orientation axis: a cone that contains every direction, the cone test never rejects the node
		device_node.packed_orientation_axis.pack(make_float3(0.0f, 0.0f, 1.0f));

		widened_theta_o = pi;
	}
	else
	{
		device_node.packed_orientation_axis.pack(orientation_axis);
		float3_t decoded_axis = device_node.packed_orientation_axis.unpack();

		// Angle between the axis and its decoded value, in double precision and with atan2: the acos of a dot product this close to 1 would
		// lose most of its bits
		double cross_x	   = static_cast<double>(orientation_axis.y) * decoded_axis.z - static_cast<double>(orientation_axis.z) * decoded_axis.y;
		double cross_y	   = static_cast<double>(orientation_axis.z) * decoded_axis.x - static_cast<double>(orientation_axis.x) * decoded_axis.z;
		double cross_z	   = static_cast<double>(orientation_axis.x) * decoded_axis.y - static_cast<double>(orientation_axis.y) * decoded_axis.x;
		double dot_product = static_cast<double>(orientation_axis.x) * decoded_axis.x + static_cast<double>(orientation_axis.y) * decoded_axis.y +
							 static_cast<double>(orientation_axis.z) * decoded_axis.z;
		double axis_error = std::atan2(std::sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z), dot_product);

		// Covers the float rounding of the decoding on the GPU, whose results may differ from the decoding here by a few ulps
		double rounding_margin = 1.0e-6;

		// A direction within theta_o of the axis is within theta_o + axis_error of the decoded axis
		widened_theta_o = std::min(pi, static_cast<double>(theta_o) + axis_error + rounding_margin);
	}

	double cos_widened_theta_o = std::cos(widened_theta_o);
	float cos_theta_o		   = static_cast<float>(cos_widened_theta_o);

	// Rounded toward -1: the float cosine is the cosine of an angle at least as wide as the widened cone. For a flat light (theta_o = 0), the
	// cosine of the widened angle rounds to 1.0f and would give back a cone of angle 0
	if (static_cast<double>(cos_theta_o) > cos_widened_theta_o)
		cos_theta_o = std::nextafter(cos_theta_o, -1.0f);

	device_node.cos_theta_o = cos_theta_o;
}

void LightTreeSGBuilder::set_device_node_bounds(LightTreeSGNodeDevice& device_node, const AABB& bounds)
{
	float levels_per_unit = 0.0f;
	if (device_node.support_radius > 0.0f)
		levels_per_unit = LightTreeSGNodeDevice::BOUNDS_OFFSET_QUANTIZATION_LEVELS / device_node.support_radius;

	float3_t min_offsets = bounds.mini - device_node.spatial_mean;
	float3_t max_offsets = bounds.maxi - device_node.spatial_mean;

	device_node.packed_bounds_offsets_x = pack_bounds_offsets(min_offsets.x, max_offsets.x, levels_per_unit);
	device_node.packed_bounds_offsets_y = pack_bounds_offsets(min_offsets.y, max_offsets.y, levels_per_unit);
	device_node.packed_bounds_offsets_z = pack_bounds_offsets(min_offsets.z, max_offsets.z, levels_per_unit);
}

unsigned int LightTreeSGBuilder::pack_bounds_offsets(float min_offset, float max_offset, float levels_per_unit)
{
	// Rounded outward and then moved one more level outward: the GPU decodes spatial_mean + offset with float roundings, which move the
	// decoded bound by much less than a level, but possibly toward the inside of the bounds
	int min_level = static_cast<int>(std::floor(static_cast<double>(min_offset) * levels_per_unit)) - 1;
	int max_level = static_cast<int>(std::ceil(static_cast<double>(max_offset) * levels_per_unit)) + 1;

	// 'support_radius' bounds the offsets up to its float rounding: the levels only reach +-32767 for a bound at 'support_radius', two levels
	// past BOUNDS_OFFSET_QUANTIZATION_LEVELS
	min_level = std::max(min_level, -32767);
	max_level = std::min(max_level, 32767);

	return (static_cast<unsigned int>(min_level) & 0xFFFFu) | ((static_cast<unsigned int>(max_level) & 0xFFFFu) << 16);
}

void LightTreeSGBuilder::cleanup()
{
	m_light_tree_ats_builder.cleanup();
	m_nodes.clear();
	m_tree_cut_node_indices.clear();
	m_effective_tree_cut_size = 0;
	m_second_tree_cut_node_indices.clear();
	m_effective_second_tree_cut_size = 0;
}

void LightTreeSGBuilder::update_ats_builder_options()
{
	LightTreeATSBuilderOptions& ats_builder_options			= m_light_tree_ats_builder.get_build_options();
	ats_builder_options.build_split_method					= m_build_options.build_split_method;
	ats_builder_options.bin_count							= m_build_options.bin_count;
	ats_builder_options.cost_function						= m_build_options.cost_function;
	ats_builder_options.stop_splitting_if_cost_not_worth_it = m_build_options.stop_splitting_if_cost_not_worth_it;
	ats_builder_options.max_triangles_per_leaf				= m_build_options.max_triangles_per_leaf;
}

LightTreeSGBuilderOptions& LightTreeSGBuilder::get_build_options()
{
	return m_build_options;
}

int LightTreeSGBuilder::get_tree_cut_size() const
{
	return m_build_options.tree_cut_size;
}

void LightTreeSGBuilder::set_tree_cut_size(int tree_cut_size)
{
	m_build_options.tree_cut_size = hippt::clamp(1, 2000000000, tree_cut_size);
}

int LightTreeSGBuilder::get_second_tree_cut_size() const
{
	return m_second_tree_cut_size;
}

void LightTreeSGBuilder::set_second_tree_cut_size(int second_tree_cut_size)
{
	m_second_tree_cut_size = hippt::clamp(1, LearningToClusterMaximumLightCutSize, second_tree_cut_size);
}

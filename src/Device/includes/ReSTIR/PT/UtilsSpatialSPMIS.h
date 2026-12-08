/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_UTILS_SPATIAL_SPMIS_H
#define DEVICE_RESTIR_PT_UTILS_SPATIAL_SPMIS_H

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/Intersect.h"
#include "Device/includes/LightSampling/Envmap.h"
#include "Device/includes/ReSTIR/NeighborSimilarity.h"
#include "Device/includes/ReSTIR/PT/TargetFunction.h"
#include "Device/includes/ReSTIR/Surface.h"

#include "HostDeviceCommon/RenderData.h"

/**
 * Whether 'cell_index' is one of the 'cell_count' first entries of 'cells' (false for an empty list)
 */
HIPRT_DEVICE bool spmis_cell_in_list(unsigned int cell_index, const unsigned int* cells, int cell_count)
{
	for (int i = 0; i < cell_count; i++)
		if (cells[i] == cell_index)
			return true;

	return false;
}

/**
 * Searches for a cell to reuse from around the center pixel, with increasing search radius
 *
 * The 'excluded_cell_count' first cells of 'excluded_cells' cannot be selected (the center cell included): used by the union domain reuse to search
 * cells that are not in its domain yet. If every cell the search finds is excluded, HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX is returned
 */
HIPRT_DEVICE unsigned int spmis_search_reuse_cell_index(const HIPRTRenderData& render_data,
														unsigned int center_pixel_index,
														int2_t center_pixel_coords,
														const ReSTIRPTSurface& center_pixel_surface,
														unsigned int center_cell_index,
														unsigned int center_cell_weight,
														float radius,
														unsigned int max_search_iterations,
														float distance_scaling,
														unsigned int& out_selected_pixel_index,
														unsigned int& out_selected_cell_confidence_sum,
														Xorshift32Generator& rng,
														const unsigned int* excluded_cells = nullptr,
														int excluded_cell_count			   = 0)
{
	const ReSTIRPTSPMISSettings& spmis_settings = render_data.render_settings.restir_pt_settings.spmis_settings;

	// Variables for WRS, starting with the center cell selected
	float weight_sum				 = center_cell_weight;
	unsigned int selected_cell_index = center_cell_index;
	out_selected_pixel_index		 = center_pixel_index;
	out_selected_cell_confidence_sum = center_cell_weight;

	if (spmis_cell_in_list(center_cell_index, excluded_cells, excluded_cell_count))
	{
		// The center cell is excluded, starting the WRS with nothing selected
		weight_sum						 = 0.0f;
		selected_cell_index				 = HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;
		out_selected_pixel_index		 = HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;
		out_selected_cell_confidence_sum = 0;
	}

	for (unsigned int search_iteration = 0; search_iteration < max_search_iterations;
		 search_iteration++, radius *= spmis_settings.neighboring_cell_search_radius_increment)
	{
		int2_t random_offset = make_int2(radius * (rng() * 2.0f - 1.0f), radius * (rng() * 2.0f - 1.0f));
		// This searches in a square for simplicity, not a disk but that's fine
		int2_t neighbor_coords = center_pixel_coords + random_offset;

		// If out of the viewport, mirroring the coordinates on the borders
		if (neighbor_coords.x < 0)
			neighbor_coords.x = -neighbor_coords.x;
		else if (neighbor_coords.x >= render_data.render_settings.render_resolution.x)
			neighbor_coords.x = 2 * render_data.render_settings.render_resolution.x - neighbor_coords.x - 1;

		if (neighbor_coords.y < 0)
			neighbor_coords.y = -neighbor_coords.y;
		else if (neighbor_coords.y >= render_data.render_settings.render_resolution.y)
			neighbor_coords.y = 2 * render_data.render_settings.render_resolution.y - neighbor_coords.y - 1;

		// A single reflection can remain outside a small viewport when the search radius exceeds its dimensions.
		if (neighbor_coords.x < 0 || neighbor_coords.x >= render_data.render_settings.render_resolution.x || neighbor_coords.y < 0 ||
			neighbor_coords.y >= render_data.render_settings.render_resolution.y)
			continue;

		unsigned int neighbor_pixel_index = neighbor_coords.x + neighbor_coords.y * render_data.render_settings.render_resolution.x;

		unsigned int neighbor_cell_index = spmis_settings.all_pixel_hashes[neighbor_pixel_index];
		if (neighbor_cell_index == HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX)
			// Hit a pixel that doesn't have a valid cell index, skipping
			continue;
		else if (neighbor_cell_index == center_cell_index)
			// Hit a pixel that has the same cell index as the center pixel, skipping because we already accounted for the center cell at the beginning
			continue;
		else if (spmis_cell_in_list(neighbor_cell_index, excluded_cells, excluded_cell_count))
			continue;

		if (!check_neighbor_similarity_heuristics(render_data, neighbor_pixel_index, center_pixel_index, center_pixel_surface.shading_point,
												  center_pixel_surface.geometric_normal))
			// Neighbor doesn't pass the similarity heuristics, skipping
			continue;

		unsigned int neighbor_cell_weight = spmis_settings.cell_confidence_sums[neighbor_cell_index];

		float selection_weight = neighbor_cell_weight;
		selection_weight *= distance_scaling > 0.0f ? 1.0f / (hippt::length(neighbor_coords - center_pixel_coords) / distance_scaling) : 1.0f;

		weight_sum += selection_weight;
		if (rng() < selection_weight / weight_sum)
		{
			// Selecting this neighbor cell
			selected_cell_index				 = neighbor_cell_index;
			out_selected_pixel_index		 = neighbor_pixel_index;
			out_selected_cell_confidence_sum = neighbor_cell_weight;
		}
	}

	if (selected_cell_index == HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX)
		return HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX;

	return selected_cell_index;
}

/**
 * Radius, number of iterations and distance scaling of the SPMIS cell search (spmis_search_reuse_cell_index()) of a pixel whose cell is
 * 'center_cell_index': from the variance of the cell if 'variance_aware_reuse_radius' is on, from the SPMIS settings otherwise
 */
HIPRT_DEVICE void spmis_get_cell_search_settings(const ReSTIRPTSPMISSettings& spmis_settings,
												 unsigned int center_cell_index,
												 float& out_radius,
												 unsigned int& out_max_search_iterations,
												 float& out_distance_scaling)
{
	constexpr float variance_slider_lower_bound = 0.5f;
	constexpr float variance_slider_upper_bound = 0.725f;

	float cell_variance = spmis_settings.cell_variance[center_cell_index];
	if (cell_variance == -1.0f || cell_variance == 0.0f)
		// In case we have no variance information, default to maximum variance.
		// Same for 0 variance cells: 0 variance is basically impossible so this probably means that the cell is completely empty (no contributing reservoirs)
		// because the variance is so high (or it's a completely shadowed region)
		cell_variance = 1.0f;
	float variance_slider = hippt::clamp(0.0f, 1.0f, (cell_variance - variance_slider_lower_bound) / (1.0f - variance_slider_upper_bound));

	// Determining the search settings
	if (spmis_settings.variance_aware_reuse_radius)
	{
		out_radius				  = hippt::lerp(10.0f, 20.0f, variance_slider);
		out_max_search_iterations = hippt::lerp(2, 12, variance_slider);

		if (cell_variance > 0.65f)
			// Disabled
			out_distance_scaling = 0.0f;
		else
			out_distance_scaling = hippt::lerp(3.0f, 8.0f, 1.0f - variance_slider);
	}
	else
	{
		out_radius				  = spmis_settings.initial_search_radius;
		out_max_search_iterations = spmis_settings.neighboring_cell_max_search_iterations;
		out_distance_scaling	  = spmis_settings.distance_scaling;
	}
}

#endif // #ifndef DEVICE_RESTIR_PT_UTILS_SPATIAL_SPMIS_H

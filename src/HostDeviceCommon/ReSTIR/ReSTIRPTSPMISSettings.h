/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_INCLUDES_RESTIR_PT_COMMON_SPMIS_SETTINGS_H
#define DEVICE_INCLUDES_RESTIR_PT_COMMON_SPMIS_SETTINGS_H

#include "HostDeviceCommon/AtomicType.h"
#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"
#include "HostDeviceCommon/ReSTIR/ReSTIRPTSPMISUnionDomainSettings.h"

// Bit set in the index in cell of the pixels with a zero reservoir: see ReSTIRPTSPMISSettings::all_pixels_index_in_cell
static constexpr unsigned int RESTIR_PT_SPMIS_ZERO_RESERVOIR_INDEX_IN_CELL_FLAG = 0x80000000u;

struct ReSTIRPTSPMISSettings
{
	// Screen space tile size
	int tile_size = 32;

	// Initial radius for finding a good neighboring cell
	float initial_search_radius = 10.0f;
	// How much the search radius grows by after each step
	float neighboring_cell_search_radius_increment = 1.25f;
	// How many iterations to search for a neighboring cell
	int neighboring_cell_max_search_iterations = 8;
	// When searching for a neighboring cell to reuse from, cells further away are downweighted by 1.0f / distance_to_center_pixel to improve variance (since we
	// will then be reusing from closer pixels). However, directly weighting by the inverse distance isn't enough so we're further scaling by a controllable
	// factor. The lower this factor, the more closer cells are preferred. 0.0f turns off distance scaling.
	float distance_scaling			 = 8.0f;
	bool variance_aware_reuse_radius = true;

	int hash_normal_precision		  = 2;
	float hash_normal_jitter_strength = 0.2f;

	// Union domain reuse, the spatial reuse over the cells
	ReSTIRPTSPMISUnionDomainSettings union_domain;

	// Size of the fullscreen buffers
	unsigned int pixel_hashes_count = 0;

	// Fullscreen buffer that contains the hash cell index of a given pixel
	unsigned int* all_pixel_hashes						 = nullptr;
	AtomicType<unsigned int>* all_pixel_hashes_checksums = nullptr;

	// For each pixel, the index in its hash cell.
	//
	// A pixel with a non-zero reservoir (important pixel) holds its index in the cell. A pixel with a zero reservoir holds its index among the zero
	// reservoirs of the cell, with RESTIR_PT_SPMIS_ZERO_RESERVOIR_INDEX_IN_CELL_FLAG set: its index in the cell is that index plus
	// cell_non_zero_reservoir_counters[cell_index]
	unsigned int* all_pixels_index_in_cell = nullptr;
	// A fullscreen buffer which contains, for each cell, the list of pixel indices that belongs to that cell. Pixel indices in each cell are sorted with
	// important pixels (non-zero contribution reservoirs) first and non-important pixels after that. This buffer should be indexed as [cell_ffset +
	// index_in_cell] with cell_offset coming from the cell_offsets buffer and index_in_cell in [0, cell_pixels_counts[cell_index]], with the first
	// cell_non_zero_reservoir_counters[cell_index] pixels indices of the cell being the important pixels and the remaining ones being the non-important pixels.
	unsigned int* pixel_indices_sorted = nullptr;

	// How many **pixels** are in the cells, containing non-zero reservoirs or not
	// TODO unsigned char is enough for 8 * 8 cells
	AtomicType<unsigned short int>* cell_pixels_counters = nullptr;
	// For each cell, how many pixels have a non-zero reservoir (important pixels) in it.
	AtomicType<unsigned short int>* cell_non_zero_reservoir_counters = nullptr;
	// Cell counters but prefixed scanned so that we can know the offset of each cell
	unsigned int* cell_offsets = nullptr;
	// A global counter used to compute the offsets of each cell
	AtomicType<unsigned int>* cell_global_offset_counter = nullptr;
	// Counter of how many different cells have at least one pixel in them. This is used to know how many cells we need to build alias tables for.
	AtomicType<unsigned int>* cell_total_count_counter = nullptr;
	// For each cell, whether or not it has at least one pixel in it. This is used to increment the cell total count counter without counting multiple times the
	// same cell
	AtomicType<unsigned char>* cell_occupied = nullptr;
	// A list of size cell_total_count_counter that contains the indices of all cells that have at least one pixel in them. This is used to build the alias
	// tables of all cells that have at least one pixel in them.
	unsigned int* cell_alive_list = nullptr;
	// Sum of the confidence weights of all pixels of a given cell
	AtomicType<unsigned int>* cell_confidence_sums = nullptr;
	// For each cell, the sum of the importances c W p_hat of its important pixels, written at the first slot of the cell (cell_offsets[cell_index]) by
	// ReSTIR_PT_SPMIS_BuildAliasTables
	float* cell_importance_sums = nullptr;

	// Per-cell coefficient of variation of the contributions UCW * target_function.
	//
	// Normalized variation coefficient:
	//		coeff = sqrt(Var(X) / Mean^2)
	//		normalized coeff = coeff / (1 + coeff) to be in [0, 1]
	// Computed by ReSTIR_PT_SPMIS_ComputeCellsVariance.
	float* cell_variance = nullptr;
};

#endif // #ifndef DEVICE_INCLUDES_RESTIR_PT_COMMON_SPMIS_SETTINGS_H

/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_SPMIS_BUILD_ALIAS_TABLES_H
#define KERNELS_RESTIR_SPMIS_BUILD_ALIAS_TABLES_H

#include "Device/includes/Compute/Common/WarpBlockScan.h"
#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/RenderData.h"

// Maximum number of non-zero pixels per cell: the GPU kernel scans a cell with one block of 1024 threads
#define RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE 1024u

/**
 * Writes the alias table entry 'index' of a cell: the probability of keeping the bin and the index (in the cell) of its alias
 */
HIPRT_DEVICE void spmis_write_alias_table_entry(float* cell_alias_table, unsigned int index, float probability, unsigned int alias)
{
	cell_alias_table[index * RESTIR_PT_SPMIS_UNION_DOMAIN_ALIAS_TABLE_FLOAT_COUNT + 0] = probability;
	// Exact as a float: the cells have at most RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE pixels
	cell_alias_table[index * RESTIR_PT_SPMIS_UNION_DOMAIN_ALIAS_TABLE_FLOAT_COUNT + 1] = static_cast<float>(alias);
}

/**
 * Builds the alias table of one cell from its importances scaled so that they sum to 'count' (an importance of 1 is the average), with the sweeping
 * construction: one pointer runs over the light entries (scaled importance <= 1), one over the heavy entries (> 1). The current heavy entry fills
 * the bins of the light entries until its remaining mass drops to 1 or below, it then becomes a bin itself, filled by the next heavy entry.
 *
 * Every entry is written exactly once. The entries that the rounding of the remaining mass leaves unassigned at the end get a probability of 1
 */
HIPRT_DEVICE void spmis_build_cell_alias_table(const float* scaled_importances, unsigned int count, float* cell_alias_table)
{
	unsigned int light = 0;
	while (light < count && scaled_importances[light] > 1.0f)
		light++;

	unsigned int heavy = 0;
	while (heavy < count && scaled_importances[heavy] <= 1.0f)
		heavy++;

	float heavy_remaining_mass = heavy < count ? scaled_importances[heavy] : 0.0f;

	// Runs until the heavy entries are exhausted, not the light ones: a heavy entry whose remaining mass dropped to 1 or below after the last light
	// entry still needs the next heavy entry to fill its bin
	while (heavy < count)
	{
		if (heavy_remaining_mass > 1.0f)
		{
			if (light >= count)
				// Remaining mass above 1 with no light entry left: rounding only
				break;

			// The heavy entry fills the rest of the bin of the light entry
			float light_probability = scaled_importances[light];
			spmis_write_alias_table_entry(cell_alias_table, light, light_probability, heavy);
			heavy_remaining_mass -= 1.0f - light_probability;

			light++;

			while (light < count && scaled_importances[light] > 1.0f)
				light++;
		}
		else
		{
			// The heavy entry has become light: its bin is filled by the next heavy entry
			unsigned int next_heavy = heavy + 1;
			while (next_heavy < count && scaled_importances[next_heavy] <= 1.0f)
				next_heavy++;

			if (next_heavy >= count)
				break;

			spmis_write_alias_table_entry(cell_alias_table, heavy, heavy_remaining_mass, next_heavy);
			heavy_remaining_mass = scaled_importances[next_heavy] - (1.0f - heavy_remaining_mass);
			heavy				 = next_heavy;
		}
	}

	// Entries left by the rounding of the remaining mass: the current heavy entry, the heavy entries after it and the light entries not reached
	for (unsigned int index = heavy; index < count; index++)
		if (scaled_importances[index] > 1.0f)
			spmis_write_alias_table_entry(cell_alias_table, index, 1.0f, index);

	for (unsigned int index = light; index < count; index++)
		if (scaled_importances[index] <= 1.0f)
			spmis_write_alias_table_entry(cell_alias_table, index, 1.0f, index);
}

#ifdef __KERNELCC__
/**
 * Inclusive prefix sums of two values and one count over a block of 1024 threads, with the two synchronizations of a single scan
 */
HIPRT_DEVICE void spmis_block_prefix_scan_inclusive_triple(float& first_value, float& second_value, unsigned int& count_value)
{
	unsigned int lane		= threadIdx.x & 31;
	unsigned int warp_index = threadIdx.x >> 5;

	__shared__ float first_warp_scans[32];
	__shared__ float second_warp_scans[32];
	__shared__ unsigned int count_warp_scans[32];

	float first_warp_scan		 = warp_prefix_scan_inclusive<float>(first_value);
	float second_warp_scan		 = warp_prefix_scan_inclusive<float>(second_value);
	unsigned int count_warp_scan = warp_prefix_scan_inclusive<unsigned int>(count_value);

	// The last lane of a wave holds the sums of the wave
	if (lane == 31)
	{
		first_warp_scans[warp_index]  = first_warp_scan;
		second_warp_scans[warp_index] = second_warp_scan;
		count_warp_scans[warp_index]  = count_warp_scan;
	}

	__syncthreads();

	// The first wave scans the sums of the 32 waves of the block
	if (warp_index == 0)
	{
		float first_warp_sums_scan		  = warp_prefix_scan_inclusive<float>(first_warp_scans[lane]);
		float second_warp_sums_scan		  = warp_prefix_scan_inclusive<float>(second_warp_scans[lane]);
		unsigned int count_warp_sums_scan = warp_prefix_scan_inclusive<unsigned int>(count_warp_scans[lane]);

		first_warp_scans[lane]	= first_warp_sums_scan;
		second_warp_scans[lane] = second_warp_sums_scan;
		count_warp_scans[lane]	= count_warp_sums_scan;
	}

	__syncthreads();

	first_value	 = first_warp_scan;
	second_value = second_warp_scan;
	count_value	 = count_warp_scan;

	if (warp_index > 0)
	{
		first_value += first_warp_scans[warp_index - 1];
		second_value += second_warp_scans[warp_index - 1];
		count_value += count_warp_scans[warp_index - 1];
	}
}

/**
 * Smallest index of the non-decreasing 'counts' whose count is above 'threshold', 'count' if there is none
 */
HIPRT_DEVICE unsigned int spmis_alias_table_first_count_above(const unsigned int* counts, unsigned int count, unsigned int threshold)
{
	unsigned int left  = 0;
	unsigned int right = count;

	while (left < right)
	{
		unsigned int middle = (left + right) / 2;

		if (counts[middle] > threshold)
			right = middle;
		else
			left = middle + 1;
	}

	return left;
}

/**
 * Smallest index of the non-decreasing 'values' whose value is above 'threshold' ('or_equal': at or above), 'count' if there is none
 */
HIPRT_DEVICE unsigned int spmis_alias_table_first_value_above(const float* values, unsigned int count, float threshold, bool or_equal)
{
	unsigned int left  = 0;
	unsigned int right = count;

	while (left < right)
	{
		unsigned int middle = (left + right) / 2;
		float value			= values[middle];

		bool above = or_equal ? value >= threshold : value > threshold;
		if (above)
			right = middle;
		else
			left = middle + 1;
	}

	return left;
}

/**
 * Alias table of the alive cell 'cell_alive_index' and sum of its importances (ReSTIRPTSPMISSettings::cell_importance_sums), built by a block of 1024
 * threads, one thread per entry.
 *
 * Same table as the sweeping construction (spmis_build_cell_alias_table()) in exact arithmetic. With D(k) the sum of the deficits
 * (1 - scaled importance) of the first k light entries and E(m) the sum of the excesses (scaled importance - 1) of the first m heavy entries, the
 * sweep serves the light entry k with the first heavy entry m such that E(m) > D(k - 1), and the heavy entry m becomes a bin after the first light
 * entry k such that D(k) >= E(m), with the probability 1 + E(m) - D(k) and the next heavy entry as its alias. Both sums are prefix sums over the
 * cell and both searches are binary searches in them: every entry finds its own probability and alias, where the sweep is a sequential loop over
 * the cell that a single thread of the block would run
 */
HIPRT_DEVICE void spmis_build_cell_alias_table_block(unsigned short int* cell_non_zero_reservoir_counters,
													 unsigned int* cell_offsets,
													 unsigned int* cell_alive_list,
													 unsigned int* pixel_indices_sorted,
													 ReSTIRPTReservoir* input_reservoirs,
													 float* cell_importance_sums,
													 float* cell_alias_tables,
													 unsigned int size,
													 unsigned int cell_alive_index)
{
	unsigned int cell_index = cell_alive_list[cell_alive_index];
	if (cell_index >= size)
		return;

	unsigned int count = hippt::min(static_cast<unsigned int>(cell_non_zero_reservoir_counters[cell_index]), RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE);
	if (count == 0)
		// No table to build
		return;

	unsigned int index_in_cell = threadIdx.x;
	unsigned int cell_offset   = cell_offsets[cell_index];
	bool in_cell			   = index_in_cell < count;

	float importance = 0.0f;
	if (in_cell)
	{
		const ReSTIRPTReservoir& input_reservoir = input_reservoirs[pixel_indices_sorted[cell_offset + index_in_cell]];

		// Importance c W p_hat of the pixel
		importance = input_reservoir.UCW * input_reservoir.sample.target_function * input_reservoir.confidence;
	}

	float importance_prefix = block_prefix_scan_exclusive<1024>(importance);

	__shared__ float importance_sum;
	if (index_in_cell == count - 1)
		importance_sum = importance_prefix + importance;

	__syncthreads();

	// The sum of the importances of the cell is stored at the first slot of the cell, the union domain reuse reads it
	if (index_in_cell == 0)
		cell_importance_sums[cell_offset] = importance_sum;

	// Importances scaled so that they sum to 'count': an importance of 1 is the average
	float importance_scale	= count / importance_sum;
	float scaled_importance = importance * importance_scale;

	bool heavy	  = in_cell && scaled_importance > 1.0f;
	float deficit = (in_cell && !heavy) ? 1.0f - scaled_importance : 0.0f;
	float excess  = heavy ? scaled_importance - 1.0f : 0.0f;

	__shared__ float deficit_sums[RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE];
	__shared__ float excess_sums[RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE];
	// Number of heavy entries up to each entry. The next heavy entry is found by rank: two heavy entries have the same excess sum when the excess of
	// the second one is below the rounding of the sum, and a search by excess sum would skip one of them
	__shared__ unsigned int heavy_counts[RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE];

	float deficit_sum		 = deficit;
	float excess_sum		 = excess;
	unsigned int heavy_count = heavy ? 1u : 0u;
	spmis_block_prefix_scan_inclusive_triple(deficit_sum, excess_sum, heavy_count);

	deficit_sums[index_in_cell] = deficit_sum;
	excess_sums[index_in_cell]	= excess_sum;
	heavy_counts[index_in_cell] = heavy_count;

	__syncthreads();

	if (!in_cell)
		return;

	// Entries that the rounding of the sums leaves unassigned: probability of 1, as in the sweeping construction
	float probability  = 1.0f;
	unsigned int alias = index_in_cell;

	if (heavy)
	{
		unsigned int next_heavy	   = spmis_alias_table_first_count_above(heavy_counts, count, heavy_count);
		unsigned int handoff_light = spmis_alias_table_first_value_above(deficit_sums, count, excess_sum, true);

		if (next_heavy < count && handoff_light < count)
		{
			probability = hippt::clamp(0.0f, 1.0f, 1.0f - (deficit_sums[handoff_light] - excess_sum));
			alias		= next_heavy;
		}
	}
	else
	{
		float previous_deficit_sum = index_in_cell > 0 ? deficit_sums[index_in_cell - 1] : 0.0f;

		unsigned int serving_heavy = spmis_alias_table_first_value_above(excess_sums, count, previous_deficit_sum, false);
		if (serving_heavy < count)
		{
			probability = scaled_importance;
			alias		= serving_heavy;
		}
	}

	spmis_write_alias_table_entry(cell_alias_tables + cell_offset * RESTIR_PT_SPMIS_UNION_DOMAIN_ALIAS_TABLE_FLOAT_COUNT, index_in_cell, probability, alias);
}
#endif // #ifdef __KERNELCC__

/**
 * Alias tables of the cells (ReSTIRPTSPMISUnionDomainSettings::cell_alias_tables), read by stage 1 of the neighbor selection of the union domain reuse.
 *
 * Every non-zero pixel of a cell is sampled proportionally to its importance c W p_hat. Sampling the table costs one load where inverting a CDF of the
 * cell would cost the dependent loads of a binary search.
 *
 * Also writes the sum of the importances of each cell to ReSTIRPTSPMISSettings::cell_importance_sums, at the first slot of the cell
 */
#ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
__launch_bounds__(RESTIR_PT_SPMIS_ALIAS_TABLE_BLOCK_SIZE) ReSTIR_PT_SPMIS_BuildAliasTables(unsigned short int* cell_non_zero_reservoir_counters,
																						   unsigned int* cell_offsets,
																						   unsigned int* cell_alive_list,
																						   unsigned int* pixel_indices_sorted,
																						   ReSTIRPTReservoir* input_reservoirs,
																						   float* cell_importance_sums,
																						   float* cell_alias_tables,
																						   unsigned int* cell_alive_count,
																						   unsigned int size)
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void)
inline ReSTIR_PT_SPMIS_BuildAliasTables(AtomicType<unsigned short int>* cell_non_zero_reservoir_counters,
										unsigned int* cell_offsets,
										unsigned int* cell_alive_list,
										unsigned int cell_alive_count,
										unsigned int* pixel_indices_sorted,
										ReSTIRPTReservoir* input_reservoirs,
										float* cell_importance_sums,
										float* cell_alias_tables)
#endif // #ifdef __KERNELCC__
{
#ifndef __KERNELCC__
	float scaled_importances[RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE];

	for (unsigned int cell_alive_index = 0; cell_alive_index < cell_alive_count; cell_alive_index++)
	{
		unsigned int cell_index = cell_alive_list[cell_alive_index];

		unsigned int count = hippt::min(static_cast<unsigned int>(cell_non_zero_reservoir_counters[cell_index]), RESTIR_PT_SPMIS_ALIAS_TABLE_MAX_CELL_SIZE);
		if (count == 0)
			continue;

		unsigned int cell_offset = cell_offsets[cell_index];

		float importance_sum = 0.0f;
		for (unsigned int index_in_cell = 0; index_in_cell < count; index_in_cell++)
		{
			const ReSTIRPTReservoir& input_reservoir = input_reservoirs[pixel_indices_sorted[cell_offset + index_in_cell]];

			// Importance c W p_hat of the pixel, scaled below once the sum is known
			scaled_importances[index_in_cell] = input_reservoir.UCW * input_reservoir.sample.target_function * input_reservoir.confidence;
			importance_sum += scaled_importances[index_in_cell];
		}

		// The sum of the importances of the cell is stored at the first slot of the cell, the union domain reuse reads it
		cell_importance_sums[cell_offset] = importance_sum;

		// Importances scaled so that they sum to 'count': an importance of 1 is the average
		float importance_scale = count / importance_sum;
		for (unsigned int index_in_cell = 0; index_in_cell < count; index_in_cell++)
			scaled_importances[index_in_cell] *= importance_scale;

		spmis_build_cell_alias_table(scaled_importances, count, cell_alias_tables + cell_offset * RESTIR_PT_SPMIS_UNION_DOMAIN_ALIAS_TABLE_FLOAT_COUNT);
	}
#else  // #ifndef __KERNELCC__
	// The grid has a fixed number of blocks: the host launches this kernel without reading the number of alive cells back. Each block loops over the
	// cells
	unsigned int alive_count = *cell_alive_count;
	for (unsigned int cell_alive_index = blockIdx.x; cell_alive_index < alive_count; cell_alive_index += gridDim.x)
	{
		spmis_build_cell_alias_table_block(cell_non_zero_reservoir_counters, cell_offsets, cell_alive_list, pixel_indices_sorted, input_reservoirs,
										   cell_importance_sums, cell_alias_tables, size, cell_alive_index);

		// The next cell of the block rewrites the shared sums that the threads may still be reading to build the table of this cell
		__syncthreads();
	}
#endif // #ifndef __KERNELCC__
}

#endif // #ifndef KERNELS_RESTIR_SPMIS_BUILD_ALIAS_TABLES_H

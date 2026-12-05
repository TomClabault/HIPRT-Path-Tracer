/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_RESTIR_PT_SPMIS_UNION_DOMAIN_SETTINGS_H
#define HOST_DEVICE_RESTIR_PT_SPMIS_UNION_DOMAIN_SETTINGS_H

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"
#include "HostDeviceCommon/ReSTIR/ReSTIRPTSPMISUnionDomainShadowSplitBuffers.h"

/**
 * Settings of the SPMIS "union domain" spatial reuse, see SpatialSPMISUnionDomain.h:
 *	- the reuse domain of a pixel is the union of up to RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_CELLS distinct SPMIS cells found by the SPMIS cell search
 *	- the neighbors are sampled with a two-stage selection: one pool of candidates drawn approximately proportionally to the visibility-free shifted
 *	  integrand (closed form on compact neighbor records), then the neighbors chosen among the visible candidates of the pool
 *	- the MIS weights are stochastic group-wise MIS weights (generalization of the stochastic pairwise MIS weights, see SpatialGroupwiseMISWeight.h)
 *
 * Only used when ReSTIRPTSettings::do_spmis_union_domain_reuse() returns true: the group-wise MIS weights are only an exact partition of unity when all
 * the input reservoirs have the same confidence, which requires no temporal reuse and a single spatial reuse pass. The legacy SPMIS spatial reuse runs
 * otherwise
 */
struct ReSTIRPTSPMISUnionDomainSettings
{
	bool do_union_domain_reuse = true;

	// How many neighbors are resampled from the union domain. Replaces ReSTIRPTSpatialPassSettings::reuse_neighbor_count. Clamped to
	// [1, RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_NEIGHBORS]
	int neighbor_count = 3;
	// How many groups of RESTIR_PT_SPMIS_UNION_DOMAIN_MIS_GROUP_SIZE pixels (one shadow ray each) estimate the MIS weight of the canonical sample.
	// canonical_group_count x RESTIR_PT_SPMIS_UNION_DOMAIN_MIS_GROUP_SIZE is at most RESTIR_PT_SPMIS_UNION_DOMAIN_USTAT_MAX_PROBES (probes beyond that are
	// not traced)
	int canonical_group_count = 2;

	// Domains with at most that many non-zero neighbors are sampled exactly (streaming over all their neighbors). Larger domains draw that many
	// stratified candidates in total, split over the neighbors, through the alias tables of the cells.
	//
	// A candidate costs no ray: 32 candidates with a visibility pool of 5 and 2 canonical groups measured faster and at least as good as 16 candidates
	// with a pool of 6 and 3 canonical groups
	//
	// budget_switch_total_neighbor_budget replaces it on the scenes where the automatic switch below picks it
	int total_neighbor_budget = 32;
	// The neighbors are taken among the visible candidates of ONE pool of visibility_pool_size candidates for the pixel (one shadow ray each, whatever
	// neighbor_count), see the neighbor selection of SpatialSPMISUnionDomain.h. Clamped to [1, RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_VISIBILITY_POOL_SIZE]
	int visibility_pool_size = 5;

	// Host only, automatic switch of the neighbor budget: when > 0, the first frame after a reset renders with total_neighbor_budget and measures the
	// share of its lit pixels whose luminance is near-black compared to the pixels around them. Below this share, the budget is
	// budget_switch_total_neighbor_budget until the next reset, total_neighbor_budget otherwise.
	//
	// More candidates only pay where most pixels already receive a sample worth shading: where many pixels are near-black at one sample per pixel,
	// the error is made of the pixels without any valid sample, which more candidates among the same neighbors do not change, while the candidates
	// cost the same in every pixel
	float budget_switch_maximum_near_black_share = 0.045f;
	// Total neighbor budget of the scenes where the automatic switch picks it
	int budget_switch_total_neighbor_budget = 128;

	// Set by the renderer every frame: the total neighbor budget picked by the automatic switch, 0 when it picked none (total_neighbor_budget is used)
	int switched_total_neighbor_budget = 0;
	// Lit pixels and near-black lit pixels of the frame that the automatic switch measures. Set by the renderer while it measures, nullptr otherwise
	unsigned int* budget_switch_counters = nullptr;

	// For every pixel with a non-zero spatial reuse input reservoir, RESTIR_PT_SPMIS_UNION_DOMAIN_NEIGHBOR_RECORD_FLOAT_COUNT floats at the slot of the
	// pixel in its cell (same indexing as pixel_indices_sorted), built every frame by ReSTIR_PT_SPMIS_BuildNeighborRecords
	float* neighbor_records = nullptr;
	// Alias table of every cell, RESTIR_PT_SPMIS_UNION_DOMAIN_ALIAS_TABLE_FLOAT_COUNT floats per non-zero pixel of the cell (same slots as
	// neighbor_records): same distribution as the CDF of the cell, sampled by stage 1 of the neighbor selection. Built every frame by
	// ReSTIR_PT_SPMIS_BuildAliasTables
	float* cell_alias_tables = nullptr;
	// Per-pixel cache of the union domain (RESTIR_PT_SPMIS_UNION_DOMAIN_CACHE_STRIDE unsigned ints per pixel) so that the cell search only runs when the cache
	// is empty. Emptied whenever the reuse cell cache all_pixels_reuse_cell_pixel_index is
	unsigned int* domain_cache = nullptr;
	// State that crosses the kernels of the spatial reuse (SpatialSPMISUnionDomainShadowSplit.h), set by the renderer while the union domain reuse runs
	ReSTIRPTSPMISUnionDomainShadowSplitBuffers shadow_split_buffers;
};

#endif // #ifndef HOST_DEVICE_RESTIR_PT_SPMIS_UNION_DOMAIN_SETTINGS_H

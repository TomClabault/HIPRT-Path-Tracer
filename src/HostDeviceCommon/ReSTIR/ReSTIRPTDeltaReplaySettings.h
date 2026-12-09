/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_RESTIR_PT_DELTA_REPLAY_SETTINGS_H
#define HOST_DEVICE_RESTIR_PT_DELTA_REPLAY_SETTINGS_H

#include "Device/includes/GBufferDevice.h"

#include "HostDeviceCommon/Color.h"
#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"

struct ReSTIRPTReservoir;

// Classes of the selected initial candidate of a pixel (ReSTIRPTDeltaReplaySettings::sample_classes):
//	- 0: the path took a continuous lobe at the primary hit (or the candidate is a light sample of the primary hit), reused with the reconnection shift
//	- k in [1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS]: the path took a perfectly smooth reflection lobe at its first k vertices, its reconnection vertex is
//	  the vertex after the first vertex past them
//	- RESTIR_PT_DELTA_REPLAY_CLASS_EXACT: the BSDF candidate found at the end of the delta chain (emitter or sky), evaluated exactly per pixel
#define RESTIR_PT_DELTA_REPLAY_CLASS_CONTINUOUS 0u
#define RESTIR_PT_DELTA_REPLAY_CLASS_EXACT		15u

/**
 * Hit of the delta bounce of the pixel's own path at a level of the delta replay shift (the vertex that the BSDF sample of the delta lobe found): the
 * mirror point of the pixel at that level is then this hit, not a traced ray, so that the own sample of the pixel lies on the path of its own mirror point
 */
struct ReSTIRPTDeltaReplayOwnHit
{
	float3_t position	= { 0.0f, 0.0f, 0.0f };
	int primitive_index = -1;

	float2_t texcoords = { 0.0f, 0.0f };

	Octahedral24BitNormalPadded32b shading_normal;
	// Facing the ray, as HitInfo::geometric_normal
	Octahedral24BitNormalPadded32b geometric_normal;
	// HitInfo::geometry_backfacing

	bool geometry_backfacing = false;
};

/**
 * Delta replay shift of the union domain reuse of ReSTIR PT (see Device/includes/ReSTIR/PT/DeltaReplay.h for the method). Used when the kernels are
 * compiled with the ReSTIR_PT_DeltaReplayShift kernel option. Only used with the union domain reuse (do_spmis_union_domain_reuse()) and the spatial reuse
 * pass enabled: the other reuse configurations use the reconnection shift
 */
struct ReSTIRPTDeltaReplaySettings
{
	// Number of perfectly smooth reflection bounces replayed, in [1, RESTIR_PT_DELTA_REPLAY_MAX_LEVELS]. A second level costs a second mirror G-buffer
	// pass and a second reuse pass for the paths with two consecutive perfectly smooth reflections
	int levels = 1;
	// Pixels whose delta factor (product up to the level) has a luminance below this value keep the delta samples of the level at their pixel: their
	// mirror point is in no reuse domain (not hashed), the pass of the level outputs their own sample. Any value keeps the estimator unbiased (a per-pixel
	// switch between reuse and no reuse), it trades the cost of the passes of the levels against their gain where the delta part of the pixel is small
	float min_delta_factor = 0.1f;
	// Union domain settings of the passes of the levels (ReSTIRPTSPMISUnionDomainSettings), 0: those of the pass of the continuous class. A level pass
	// with a visibility pool of 2 leaves many pixels of a metallic mirror with at most one visible neighbor, which shows as dark speckles in the
	// reflections: 3 brings them down to the density of the directly seen surfaces, with no measured loss of efficiency
	int level_visibility_pool_size	= 3;
	int level_neighbor_count		= 0;
	int level_canonical_group_count = 0;
	// 0: the total neighbor budget of the pass of the continuous class, the one picked by the automatic switch of the budget included
	int level_total_neighbor_budget = 0;
	// Pixels whose delta share at the vertex of the level is below level_low_delta_share use the visibility pool size
	// level_low_delta_share_visibility_pool_size in the pass of the level, the others level_visibility_pool_size. A pool size of 0 gives every pixel
	// level_visibility_pool_size. The delta share is the part of the reflectance of the vertex that its perfectly smooth reflection lobes carry: the
	// delta factor of the vertex against the diffuse reflectance left under it, 1 for a metallic mirror, low for a perfectly smooth dielectric layer
	// over a diffuse base.
	//
	// A pixel that finds no visible neighbor in the pass of a level loses the value of its level: the whole pixel on a metallic mirror, which shows as
	// dark speckles in the reflections with less than 3 pool candidates, only the dim reflection part of a pixel whose diffuse base keeps its value.
	// The shadow rays of the pool cost the same at every pixel
	float level_low_delta_share					   = 0.5f;
	int level_low_delta_share_visibility_pool_size = 1;
	// Host only, automatic switch: when > 0, the first frame after a reset runs the shift and measures the share of the pixels with a primary hit
	// whose level-1 mirror point is reused. Below this share, the shift stays off until the next reset: the frames are then those of the reconnection
	// shift (a per-scene switch for scenes without perfectly smooth reflections, where the passes of the shift would only cost)
	float auto_minimum_reused_share = 0.05f;

	// Level of the pass that the render data is set up for: 0 for every kernel but the kernels of the delta levels, whose render data has the G-buffer,
	// the SPMIS buffers and the reservoirs of level 'current_level' in place of the primary ones
	int current_level = 0;

	// G-buffers: index 0 is the primary G-buffer (a copy, kept here because the passes of the levels replace HIPRTRenderData::g_buffer), index k is the
	// mirror G-buffer of level k: the mirror point x_{k+1}' of every pixel, first_hit_prim_index -1 where the pixel has none, view_origins the vertex of
	// level k - 1
	GBufferDevice g_buffers[RESTIR_PT_DELTA_REPLAY_MAX_LEVELS + 1];
	// Product of the delta factors of the pixel up to level k (index k - 1), zero where the mirror point of level k is not valid
	ColorRGB32F* delta_factors[RESTIR_PT_DELTA_REPLAY_MAX_LEVELS] = { nullptr };
	// Own hits of the delta bounces of the pixels' paths, per level (index k - 1)
	ReSTIRPTDeltaReplayOwnHit* own_hits[RESTIR_PT_DELTA_REPLAY_MAX_LEVELS] = { nullptr };
	// Input and output reservoirs of the pass of every level (index k - 1)
	ReSTIRPTReservoir* level_input_reservoirs[RESTIR_PT_DELTA_REPLAY_MAX_LEVELS]  = { nullptr };
	ReSTIRPTReservoir* level_output_reservoirs[RESTIR_PT_DELTA_REPLAY_MAX_LEVELS] = { nullptr };

	// Exact value of the delta chains of the pixel that end on an emitter or on the sky (the class RESTIR_PT_DELTA_REPLAY_CLASS_EXACT)
	ColorRGB32F* exact_radiance = nullptr;
	// Class of the selected initial candidate of every pixel, see RESTIR_PT_DELTA_REPLAY_CLASS_CONTINUOUS
	unsigned int* sample_classes = nullptr;
	// Number of perfectly smooth reflection bounces of the path of every pixel so far (wavefront state of the initial candidates). nullptr when the
	// shift does not run this frame
	unsigned int* path_levels = nullptr;

	// Pixels with a reused level-1 mirror point, pixels with a primary hit: the measurement of the automatic switch, written by the level-1 mirror pass
	// whenever the shift runs
	unsigned int* frame_counters = nullptr;
};

#endif // #ifndef HOST_DEVICE_RESTIR_PT_DELTA_REPLAY_SETTINGS_H

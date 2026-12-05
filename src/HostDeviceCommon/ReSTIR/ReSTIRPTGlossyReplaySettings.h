/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_RESTIR_PT_GLOSSY_REPLAY_SETTINGS_H
#define HOST_DEVICE_RESTIR_PT_GLOSSY_REPLAY_SETTINGS_H

#include "HostDeviceCommon/Color.h"
#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"
#include "HostDeviceCommon/ReSTIR/ReSTIRPTDeltaReplaySettings.h"

struct ReSTIRPTGlossyReplayInput;

// Class of the selected initial candidate of a pixel (see RESTIR_PT_DELTA_REPLAY_CLASS_CONTINUOUS): the path took the glossy specular lobe at the primary
// hit and has a vertex after the vertex that this BSDF sample found, its reconnection vertex
#define RESTIR_PT_DELTA_REPLAY_CLASS_GLOSSY 14u

// Bit of the pixel flags (padding byte of GBufferDevice::shading_normals, see SpatialTargetFunctionBSDFApproximation.h): the pixel has a glossy class
#define RESTIR_PT_GLOSSY_REPLAY_PIXEL_FLAG 4u

// Flags of ReSTIRPTGlossyReplayInput
#define RESTIR_PT_GLOSSY_REPLAY_INPUT_VALID		1u
#define RESTIR_PT_GLOSSY_REPLAY_INPUT_SHIFTABLE 2u

/**
 * Parameters of the analytic rough lobe posterior of a pixel with a glossy class, written by the prepass and read by the target function BSDF
 * approximation of the reconnection shift reuse (ReSTIR_PT_glossy_replay_approximation_rough_factor())
 */
struct ReSTIRPTGlossyReplayPixelParameters
{
	// Lobe sampling probabilities of the specular diffuse family sampler at the view direction of the pixel
	float specular_probability = 0.0f;
	float diffuse_probability  = 0.0f;
	// GGX alpha of the specular lobe
	float alpha	  = 0.0f;
	float padding = 0.0f;
};

/**
 * Glossy replay shift of the union domain reuse of ReSTIR PT (see Device/includes/ReSTIR/PT/GlossyReplay.h for the method). Only compiled with the
 * ReSTIR_PT_GlossyReplayShift kernel option. Only used with the union domain reuse (do_spmis_union_domain_reuse()) and the spatial reuse pass enabled: the
 * other reuse configurations use the reconnection shift
 */
struct ReSTIRPTGlossyReplaySettings
{
	// A specular lobe with a roughness below this value (and not perfectly smooth) is glossy
	float roughness_threshold = 0.25f;
	// Lobe footprint rule: a pixel of a glossy material has a glossy class only if the ray in the mirror direction of its view direction hits a surface
	// without a perfectly smooth lobe and if the footprint of the glossy lobe on that surface (radius 2 alpha x distance to the hit) spans fewer than
	// 'footprint_threshold' pixels of the screen at the depth of the pixel.
	//
	// Neighbors d pixels apart reflect parallel rays about d pixel footprints apart on the reflected surface: when the lobe footprint covers the
	// reuse neighborhood, the reconnection at x2 of the reconnection shift reuse already shares the lobe between the neighbors and the replay would
	// only take the paths away from it. Without a valid mirror point (sky, perfectly smooth surface), the replayed rays often fail the same way and the
	// glossy class would be left with the own sample of the pixel. Costs the mirror ray of every pixel of a glossy material, traced before the initial
	// candidates (they mark glossy samples only at the pixels with a glossy class)
	float footprint_threshold = 16.0f;
	// The reuse domain of a receiver is the set of glossy pixels of the (2 T + 1) x (2 T + 1) tiles around its tile, clipped to the image, without the
	// receiver (T <= RESTIR_PT_GLOSSY_REPLAY_MAX_TILE_RADIUS)
	int tile_radius = 1;
	// Neighbor selection: proposals drawn uniformly among the donors of the domain, slots picked among them with the proxy and the defensive share
	int proposal_count = 8;
	int slot_count	   = 1;
	// Share of the pick probability spread uniformly over the eligible proposals
	float defensive_share = 0.3f;
	// Canonical probes of the group-wise MIS weights (at least 2)
	int probe_count = 4;
	// Host only, automatic switch: when > 0, the first frame after a reset runs the shift and measures the share of the pixels with a primary hit that
	// have a shiftable glossy sample (the donors of the reuse of the glossy class). Below this share, the shift stays off until the next reset: none of
	// its passes run and the frames are those of the reconnection shift (a per-scene switch for scenes where the shift would only cost)
	float auto_minimum_donor_share = 0.01f;

	ReSTIRPTGlossyReplayPixelParameters* pixel_parameters = nullptr;
	// Generator state of the BSDF sample at the primary hit of the path of every pixel (wavefront state of the initial candidates)
	unsigned int* bsdf_seeds = nullptr;
	// 1 when the path of the pixel took the glossy specular lobe at its primary hit (wavefront state of the initial candidates)
	unsigned int* path_flags = nullptr;
	// Hit found by the glossy BSDF sample of the primary hit of the pixel's path (x2 of a glossy sample)
	ReSTIRPTDeltaReplayOwnHit* own_hits = nullptr;
	// Class of the selected initial candidate of every pixel when the delta replay shift does not run (it then holds its own class buffer)
	unsigned int* sample_classes = nullptr;
	// Glossy sample of every pixel after the split kernel. nullptr when the shift does not run this frame
	ReSTIRPTGlossyReplayInput* inputs = nullptr;

	// Per tile: number and list (RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS entries per tile) of its glossy pixels and of its pixels with a shiftable glossy
	// sample (donors)
	unsigned int* tile_glossy_counts = nullptr;
	unsigned int* tile_glossy_lists	 = nullptr;
	unsigned int* tile_donor_counts	 = nullptr;
	unsigned int* tile_donor_lists	 = nullptr;

	// Work items, item-major (item * pixel count + pixel): pixel that evaluates the item (-1: none), pixel whose sample it evaluates, luminance of the
	// integrand, geometry factor at x3
	int* item_pixels	   = nullptr;
	int* item_owners	   = nullptr;
	float* item_targets	   = nullptr;
	float* item_geometries = nullptr;
	// Integrand of the sample of every slot at the receiver (slot-major) and UCW of the pick of the slot (0: empty slot)
	ColorRGB32F* slot_values = nullptr;
	float* slot_ucws		 = nullptr;
	// Queue of the work items that trace rays (receiver * RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS + item) and its size
	unsigned int* queue		 = nullptr;
	unsigned int* queue_size = nullptr;

	// Radiance of the glossy class of every pixel with a glossy class
	ColorRGB32F* output_radiance = nullptr;

	// Pixels with a shiftable glossy sample, pixels with a primary hit: the measurement of the automatic switch, written by the build lists kernel. Only
	// set in the frame that measures, nullptr otherwise
	unsigned int* frame_counters = nullptr;
};

#endif // #ifndef HOST_DEVICE_RESTIR_PT_GLOSSY_REPLAY_SETTINGS_H

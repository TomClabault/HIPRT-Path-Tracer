/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_RESTIR_PT_MULTI_SAMPLE_OUTPUT_SETTINGS_H
#define HOST_DEVICE_RESTIR_PT_MULTI_SAMPLE_OUTPUT_SETTINGS_H

#include "HostDeviceCommon/KernelOptions/ReSTIRPTOptions.h"

// Bits of the candidate mask of a pixel (ReSTIRPTMultiSampleOutputSettings::candidate_masks): bit k (k < RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_NEIGHBORS) =
// neighbor slot k is a candidate, then the canonical sample, then the bit of the pixels that the prepare kernel finished (the output reservoir of the
// pass is the pixel's estimate: its input reservoir or an empty one)
#define RESTIR_PT_MULTI_SAMPLE_OUTPUT_CANONICAL_SLOT RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_NEIGHBORS
#define RESTIR_PT_MULTI_SAMPLE_OUTPUT_SLOT_COUNT	 (RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_NEIGHBORS + 1)
#define RESTIR_PT_MULTI_SAMPLE_OUTPUT_CANONICAL_BIT	 (1u << RESTIR_PT_MULTI_SAMPLE_OUTPUT_CANONICAL_SLOT)
#define RESTIR_PT_MULTI_SAMPLE_OUTPUT_FALLBACK_BIT	 (1u << 31)
// Passes of the union domain reuse: the pass of the reconnection shift (0), then the pass of every level of the delta replay shift
#define RESTIR_PT_MULTI_SAMPLE_OUTPUT_PASS_COUNT (RESTIR_PT_DELTA_REPLAY_MAX_LEVELS + 1)

/**
 * Multi-sample output of the union domain reuse (ReSTIR_PT_MultiSampleOutput kernel option), see Device/includes/ReSTIR/PT/MultiSampleOutput.h.
 *
 * Per pass and per pixel, the resolve kernel of the pass writes the candidates of the final resampling with their output coefficient (resampling weight
 * over resampling target function at the center pixel) and the shading evaluates all of them
 */
struct ReSTIRPTMultiSampleOutputSettings
{
	// Host only: the multi-sample output only runs in the frames where the delta replay shift runs (its automatic switch included), so it is off on
	// the scenes without mirror-like surfaces, whose frames are then those of the single-sample output: there, the evaluations of the candidates in
	// the shading mostly cost more than they gain
	bool only_with_delta_replay = true;

	// Per pass (index ReSTIRPTDeltaReplaySettings::current_level), per pixel: the candidate mask (RESTIR_PT_MULTI_SAMPLE_OUTPUT_* bits), then per slot
	// (RESTIR_PT_MULTI_SAMPLE_OUTPUT_SLOT_COUNT slots per pixel, slot-major) the pixel whose input reservoir holds the sample of the candidate and its output
	// coefficient. nullptr when the multi-sample output does not run this frame: the resolve kernel of the pass writes no candidate and the shading
	// evaluates the output reservoir of the pass
	unsigned int* candidate_masks[RESTIR_PT_MULTI_SAMPLE_OUTPUT_PASS_COUNT]	 = { nullptr };
	unsigned int* candidate_pixels[RESTIR_PT_MULTI_SAMPLE_OUTPUT_PASS_COUNT] = { nullptr };
	float* candidate_coefficients[RESTIR_PT_MULTI_SAMPLE_OUTPUT_PASS_COUNT]	 = { nullptr };
	unsigned int pixel_count												 = 0;
};

#endif // #ifndef HOST_DEVICE_RESTIR_PT_MULTI_SAMPLE_OUTPUT_SETTINGS_H

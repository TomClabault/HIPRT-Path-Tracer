/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_RESTIR_PT_GLOSSY_REPLAY_INPUT_H
#define HOST_DEVICE_RESTIR_PT_GLOSSY_REPLAY_INPUT_H

#include "Device/includes/ReSTIR/PT/Reservoir.h"

#include "HostDeviceCommon/Color.h"

/**
 * Glossy sample of a pixel after the split kernel: the initial candidates sample (reconnection vertex x3) and the data of its own path, in the measure of
 * the shift (primary sample space of the BSDF sample at x1, area at x3, see GlossyReplay.h)
 */
struct ReSTIRPTGlossyReplayInput
{
	ReSTIRPTReservoirSample sample;

	// Path contribution of the sample at its own pixel times its UCW: the own estimate
	ColorRGB32F own_contribution;
	// UCW in the measure of the shift: UCW x mixture PDF of the own BSDF sample at x1 / geometry factor of the own segment x2 -> x3
	float area_ucw = 0.0f;
	// Luminance of the integrand of the shift at the own path (the own term of the MIS weights)
	float own_target = 0.0f;
	// own_target divided by the luminance of the replay factor of x1 (BSDF * cosine / PDF): the part of the own path after x1, for the selection proxy
	float own_rest = 0.0f;
	// Geometry factor |cos at x3| / squared distance of the own segment x2 -> x3 (1 for an envmap sample)
	float own_geometry = 0.0f;
	// State of the generator of the BSDF sample at x1
	unsigned int bsdf_seed = 0;
	// RESTIR_PT_GLOSSY_REPLAY_INPUT_* flags, 0 without glossy sample
	unsigned int flags = 0;
};

#endif // #ifndef HOST_DEVICE_RESTIR_PT_GLOSSY_REPLAY_INPUT_H

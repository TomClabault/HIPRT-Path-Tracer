/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HOST_DEVICE_COMMON_RESTIR_PT_OPTIONS_H
#define HOST_DEVICE_COMMON_RESTIR_PT_OPTIONS_H

#include "HostDeviceCommon/KernelOptions/Common.h"

// This block is a security to make sure that we have everything defined otherwise this can lead
// to weird behavior because of the compiler not knowing about some macros
#ifndef KERNEL_OPTION_TRUE
#error "KERNEL_OPTION_TRUE not defined, include 'HostDeviceCommon/KernelOptions/Common.h'"
#else
#ifndef KERNEL_OPTION_FALSE
#error "KERNEL_OPTION_FALSE not defined, include 'HostDeviceCommon/KernelOptions/Common.h'"
#endif
#endif // #ifndef KERNEL_OPTION_TRUE

/**
 * What MIS weights to use when resampling neighbors (temporal / spatial)
 *
 *  - RESTIR_PT_MIS_WEIGHTS_TYPE_1_OVER_M
 *		Very simple biased weights as described in the 2020 paper (Eq. 6).
 *		Those weights are biased because they do not account for cases where
 *		we resample a sample that couldn't have been produced by some neighbors.
 *		The bias shows up as darkening, mostly at object boundaries. In GRIS vocabulary,
 *		this type of weights can be seen as confidence weights alone c_i / sum(c_j)
 *
 *  - RESTIR_PT_MIS_WEIGHTS_TYPE_1_OVER_Z
 *		Simple unbiased weights as described in the 2020 paper (Eq. 16 and Section 4.3)
 *		Those weights are unbiased but can have **extremely** bad variance when a neighbor being resampled
 *		has a very low target function (when the neighbor is a glossy surface for example).
 *		See Fig. 7 of the 2020 paper.
 *
 *  - RESTIR_PT_MIS_WEIGHTS_TYPE_MIS_LIKE
 *		Unbiased weights as proposed by Eq. 22 of the paper. Way better than 1/Z in terms of variance
 *		and still unbiased.
 *
 *  - RESTIR_PT_MIS_WEIGHTS_TYPE_MIS_GBH
 *		Unbiased MIS weights that use the generalized balance heuristic. Very good variance reduction but O(N^2) complexity,
 *		N being the number of neighbors resampled.
 *		Eq. 36 of the 2022 Generalized Resampled Importance Sampling paper.
 *
 *	- RESTIR_PT_MIS_WEIGHTS_TYPE_PAIRWISE_MIS (and the defensive version RESTIR_PT_MIS_WEIGHTS_TYPE_PAIRWISE_MIS_DEFENSIVE)
 *		Similar variance reduction to the generalized balance heuristic and only O(N) computational cost.
 *		Section 7.1.3 of "A Gentle Introduction to ReSTIR", 2023
 *
 * 	- RESTIR_PT_MIS_WEIGHTS_TYPE_SYMMETRIC_RATIO (and the defensive version RESTIR_PT_MIS_WEIGHTS_TYPE_ASYMMETRIC_RATIO)
 *		A bit more variance than pairwise MIS but way more robust to temporal correlations
 *
 *		Implementation of [Enhancing Spatiotemporal Resampling with a Novel MIS Weight, Pan et al., 2024]
 *
 * - RESTIR_PT_MIS_WEIGHTS_TYPE_STOCHASTIC_PAIRWISE_MIS (and the defensive version RESTIR_PT_MIS_WEIGHTS_TYPE_STOCHASTIC_PAIRWISE_MIS_DEFENSIVE)
 *		Importance sampling version of pairwise MIS that importance samples spatial neighbors based on the luminance of their sample, following "Stochastic
 *		Pairwise MIS for Unbiased Large-Kernel Reuse in Real-Time, Hedstrom et al. 2026"
 */
#define RESTIR_PT_MIS_WEIGHTS_TYPE_1_OVER_M							 0
#define RESTIR_PT_MIS_WEIGHTS_TYPE_1_OVER_Z							 1
#define RESTIR_PT_MIS_WEIGHTS_TYPE_MIS_LIKE							 2
#define RESTIR_PT_MIS_WEIGHTS_TYPE_MIS_GBH							 3
#define RESTIR_PT_MIS_WEIGHTS_TYPE_PAIRWISE_MIS						 4
#define RESTIR_PT_MIS_WEIGHTS_TYPE_PAIRWISE_MIS_DEFENSIVE			 5
#define RESTIR_PT_MIS_WEIGHTS_TYPE_SYMMETRIC_RATIO					 6
#define RESTIR_PT_MIS_WEIGHTS_TYPE_ASYMMETRIC_RATIO					 7
#define RESTIR_PT_MIS_WEIGHTS_TYPE_STOCHASTIC_PAIRWISE_MIS			 8
#define RESTIR_PT_MIS_WEIGHTS_TYPE_STOCHASTIC_PAIRWISE_MIS_DEFENSIVE 9

/**
 * Options are defined in a #ifndef __KERNELCC__ block because:
 *	- If they were not, the would be defined on the GPU side. However, the -D <macro>=<value> compiler option
 *		cannot override a #define statement. This means that if the #define statement are encountered by the compiler,
 *		we cannot modify the value of the macros anymore with the -D option which means no run-time switching / experimenting :(
 * - The CPU still needs the options to be able to compile the code so here they are, in a CPU-only block
 */
#ifndef __KERNELCC__

/**
 * Whether or not to use a visibility term in the target function when resampling
 * samples in ReSTIR PT. This applies to the spatial reuse pass only.
 *
 *	- KERNEL_OPTION_TRUE or KERNEL_OPTION_FALSE values are accepted. Self-explanatory
 */
#define ReSTIR_PT_SpatialTargetFunctionVisibility KERNEL_OPTION_FALSE

/**
 * How many path trees are resampled per pixel during the initial candidates generation pass.
 *
 * This is a compile time option because the loop over the path trees is the outermost loop of the initial candidates kernel: with a run-time count,
 * the compiler keeps the values it hoists out of that loop (G-buffer addresses, constants of the per-tree setup) in registers for the whole kernel. With
 * a count of 1, the loop disappears and the initial candidates kernel uses fewer registers
 *
 *	- Any integer >= 1 is accepted
 */
#define ReSTIR_PT_InitialPathTreesCount 1

/**
 * See the doc of the RESTIR_PT_MIS_WEIGHTS_TYPE macros at the top of this file for more details on the different types of MIS weights that can be used when
 * resampling spatial neighbors.
 */
#define ReSTIR_PT_MISWeightsType RESTIR_PT_MIS_WEIGHTS_TYPE_STOCHASTIC_PAIRWISE_MIS

/**
 * This is a compile time switch to enable the debug view that only outputs initial candidates to the viewport. Other debug views generally don't have compile
 * time switch but because this option can performance implications even if not selected, it's guarded by a compile time switch
 */
#define ReSTIR_PT_DebugViewShadeOnlyInitialCandidatesEnabled KERNEL_OPTION_FALSE

/**
 * Delta replay shift of the union domain reuse (spatial reuse with the stochastic pairwise MIS weights, without temporal reuse and with a single spatial
 * reuse pass, see ReSTIRPTSettings::do_spmis_union_domain_reuse()): the paths whose first vertices took a perfectly smooth reflection lobe, which the
 * reconnection shift keeps at their pixel, are reused by replaying these delta bounces at the receiver (its own mirror direction) and reconnecting at
 * the first vertex after them. One mirror G-buffer and one more union domain reuse pass per replayed level. See Device/includes/ReSTIR/PT/DeltaReplay.h
 * and ReSTIRPTDeltaReplaySettings. Every other reuse configuration keeps the reconnection shift whatever this option.
 *
 * With KERNEL_OPTION_FALSE, none of the code of the shift is compiled: the kernels are the ones of the reconnection shift
 *
 *	- KERNEL_OPTION_TRUE or KERNEL_OPTION_FALSE values are accepted
 */
#define ReSTIR_PT_DeltaReplayShift KERNEL_OPTION_TRUE

/**
 * Multi-sample output of the union domain reuse (see ReSTIR_PT_DeltaReplayShift for the conditions of the union domain reuse): the shading evaluates every
 * candidate of the final resampling of the pixel (the neighbors' samples and the canonical sample), each weighted by its resampling weight over its
 * resampling target function, instead of the one sample that the resampling selects. The conditional expectation of the single-sample estimate: unbiased,
 * with less variance, for one more path contribution evaluation per candidate in the shading. Applies to the pass of the reconnection shift and to the
 * passes of the levels of the delta replay shift. See Device/includes/ReSTIR/PT/MultiSampleOutput.h and ReSTIRPTMultiSampleOutputSettings.
 *
 * With KERNEL_OPTION_FALSE, none of its code is compiled: the kernels are the ones of the single-sample output
 *
 *	- KERNEL_OPTION_TRUE or KERNEL_OPTION_FALSE values are accepted
 */
#define ReSTIR_PT_MultiSampleOutput KERNEL_OPTION_FALSE

/**
 * Glossy replay shift of the union domain reuse (see ReSTIR_PT_DeltaReplayShift for the conditions of the union domain reuse): at the pixels whose primary
 * hit has a glossy specular lobe (specular diffuse material family, roughness below ReSTIRPTGlossyReplaySettings::roughness_threshold), the paths that
 * took that lobe, which the reconnection shift almost never moves to another pixel, are reused by replaying the BSDF sample of the primary hit at the
 * receiver (the same random numbers through the receiver's BSDF), tracing the replayed ray and reconnecting at the vertex after it. See
 * Device/includes/ReSTIR/PT/GlossyReplay.h and ReSTIRPTGlossyReplaySettings. Composes with the delta replay shift and the multi-sample output. Only runs
 * with one initial path tree per pixel and the material family routing of the wavefront initial candidates.
 *
 * With KERNEL_OPTION_FALSE, none of the code of the shift is compiled and its kernels are not compiled
 *
 *	- KERNEL_OPTION_TRUE or KERNEL_OPTION_FALSE values are accepted
 */
#define ReSTIR_PT_GlossyReplayShift KERNEL_OPTION_FALSE

/**
 * Cheap center fallback of the union domain reuse (see ReSTIR_PT_DeltaReplayShift for the conditions of the union domain reuse): the pairs (sample,
 * center pixel) whose target function BSDF approximation takes the fallback get a stand-in built from the analytic lobes the pair has, instead of the
 * full target function (ReSTIR_PT_target_function_bsdf_approximation_center_fallback_stand_in() in SpatialTargetFunctionBSDFApproximation.h).
 *
 * The spatial reuse stays unbiased: the center pixel terms only have to be > 0 wherever the integrand of the center pixel is, which the stand-in is. The
 * MIS weights and the resampling of the neighbors' samples then follow the BSDFs of these pairs less closely: more variance on the surfaces and
 * reconnection vertices outside of the analytic classes, at grazing angles and near the delta peaks of perfectly smooth lobes. The canonical sample keeps
 * its full target function, known without any evaluation, as its resampling target function. The weights kernel of the spatial reuse evaluates no full
 * BSDF, which lowers its register count.
 *
 *	- KERNEL_OPTION_TRUE or KERNEL_OPTION_FALSE values are accepted
 */
#define ReSTIR_PT_UnionDomainCheapCenterFallback KERNEL_OPTION_TRUE

#endif // #ifndef __KERNELCC__

// The code of the delta replay shift (DeltaReplay.h) is compiled with either shift: the glossy replay shift records the classes of the selected initial
// candidates and reconnects its paths with the reconnection offsets of the delta replay shift
#define RESTIR_PT_DELTA_REPLAY_CODE (ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE || ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE)

// Maximum number of perfectly smooth reflection bounces replayed by the delta replay shift (ReSTIRPTDeltaReplaySettings::levels)
#define RESTIR_PT_DELTA_REPLAY_MAX_LEVELS 2

// Maximum numbers of neighbor slots and of canonical probes of the glossy replay shift (ReSTIRPTGlossyReplaySettings)
#define RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS  4
#define RESTIR_PT_GLOSSY_REPLAY_MAX_PROBES 8
// Work items of a receiver of the glossy replay shift: a center evaluation and a companion per slot, then the canonical probes
#define RESTIR_PT_GLOSSY_REPLAY_MAX_ITEMS (2 * RESTIR_PT_GLOSSY_REPLAY_MAX_SLOTS + RESTIR_PT_GLOSSY_REPLAY_MAX_PROBES)
// Maximum number of proposals of the neighbor selection of the glossy replay shift
#define RESTIR_PT_GLOSSY_REPLAY_MAX_PROPOSALS 16
// Tiles of the reuse domains of the glossy replay shift: square tiles of that many pixels, at most that many tiles around the tile of a receiver
#define RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE		 16
#define RESTIR_PT_GLOSSY_REPLAY_TILE_PIXELS		 (RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE * RESTIR_PT_GLOSSY_REPLAY_TILE_SIZE)
#define RESTIR_PT_GLOSSY_REPLAY_MAX_TILE_RADIUS	 2
#define RESTIR_PT_GLOSSY_REPLAY_MAX_DOMAIN_TILES ((2 * RESTIR_PT_GLOSSY_REPLAY_MAX_TILE_RADIUS + 1) * (2 * RESTIR_PT_GLOSSY_REPLAY_MAX_TILE_RADIUS + 1))

#define ReSTIR_PT_SPMISHashGridCollisionResolutionMaxSteps 256
#define ReSTIR_PT_SPMISCDFLUTSize						   1024

// Maximum number of distinct SPMIS cells in the reuse domain of the union domain reuse (ReSTIRPTSPMISUnionDomainSettings)
#define RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_CELLS 4
// Maximum number of SPMIS cell searches done to find the cells of a union domain (a search may not find a new cell)
#define RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_CELL_SEARCHES 8
// Maximum value of ReSTIRPTSPMISUnionDomainSettings::neighbor_count: the per-pixel flags of the spatial reuse kernels (SpatialSPMISUnionDomainShadowSplit.h)
// hold that many neighbor slots
#define RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_NEIGHBORS 4
// Number of pixels per group of the stochastic group-wise MIS weights of the union domain reuse (SpatialGroupwiseMISWeight.h): the neighbor itself and
// one uniform companion per neighbor slot
#define RESTIR_PT_SPMIS_UNION_DOMAIN_MIS_GROUP_SIZE 2
// Maximum value of ReSTIRPTSPMISUnionDomainSettings::visibility_pool_size
#define RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_VISIBILITY_POOL_SIZE 8
// Maximum number of probes (canonical_group_count x RESTIR_PT_SPMIS_UNION_DOMAIN_MIS_GROUP_SIZE) of the canonical MIS weight of the union domain reuse,
// computed as a U-statistic over all the groups of probes. The settings window keeps canonical_group_count within this maximum and the kernels clamp the number
// of probes to it
#define RESTIR_PT_SPMIS_UNION_DOMAIN_USTAT_MAX_PROBES 8
// Number of floats of the neighbor record of a pixel (two float4, see ReSTIR_PT_SPMIS_BuildNeighborRecords)
#define RESTIR_PT_SPMIS_UNION_DOMAIN_NEIGHBOR_RECORD_FLOAT_COUNT 8u
// Number of floats of the alias table entry of a pixel slot of a cell (keep probability, alias index in the cell), see ReSTIR_PT_SPMIS_BuildAliasTables
#define RESTIR_PT_SPMIS_UNION_DOMAIN_ALIAS_TABLE_FLOAT_COUNT 2u
// Threads per block (one block per cell) of ReSTIR_PT_SPMIS_BuildAliasTables: they only load the importances, one thread builds the table
#define RESTIR_PT_SPMIS_ALIAS_TABLE_BLOCK_SIZE 128u
// Per pixel in the union domain cache: the number of cached cells then one representative pixel per cell
#define RESTIR_PT_SPMIS_UNION_DOMAIN_CACHE_STRIDE (1u + RESTIR_PT_SPMIS_UNION_DOMAIN_MAX_CELLS)
// Measurement of the automatic switch of the neighbor budget (ReSTIRPTSPMISUnionDomainSettings::budget_switch_maximum_near_black_share): a lit pixel is
// near-black when its luminance is below that fraction of the mean luminance of the (2 x radius + 1)^2 pixels around it
#define RESTIR_PT_SPMIS_UNION_DOMAIN_BUDGET_SWITCH_NEAR_BLACK_FRACTION 0.1f
#define RESTIR_PT_SPMIS_UNION_DOMAIN_BUDGET_SWITCH_BOX_RADIUS		   4

#endif // #ifndef HOST_DEVICE_COMMON_RESTIR_PT_OPTIONS_H

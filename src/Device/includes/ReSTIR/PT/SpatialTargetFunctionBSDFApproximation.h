/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_RESTIR_PT_SPATIAL_TARGET_FUNCTION_BSDF_APPROXIMATION_H
#define DEVICE_RESTIR_PT_SPATIAL_TARGET_FUNCTION_BSDF_APPROXIMATION_H

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/GBufferDevice.h"
#include "Device/includes/ReSTIR/PT/GlossyReplayPosterior.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"
#include "Device/includes/Sampling.h"

#include "HostDeviceCommon/KernelOptions/KernelOptions.h"
#include "HostDeviceCommon/RenderData.h"

/**
 * Approximation of the BSDF in the target function of the union domain reuse of ReSTIR PT. It is used by:
 *	- the MIS weights: canonical and reverse probes (ReSTIR_PT_evaluate_target_function_at_pixel()) and own terms
 *	  (ReSTIR_PT_target_function_bsdf_approximation_own_term(): a sample at its own pixel, a neighbor's sample at the center pixel, the canonical sample at
 *	  the center pixel)
 *	- the resampling weights, times the luminance of the radiance of the sample (ReSTIR_PT_resampling_target_function_bsdf_approximation()): the neighbors'
 *	  samples are only evaluated with the full BSDFs at the center pixel for the pairs that take the fallback (with the stand-in of the cheap center
 *	  fallback instead, see below)
 *	- the selection target of stage 1 of the neighbor selection: the analytic lobe of the center pixel (spmis_union_domain_center_bsdf_setup() in
 *	  SpatialSPMISUnionDomain.h)
 *
 * The lobes are stored quantized so that the cheap path below reads no material: one 8-byte record per pixel and the padding bytes of the sample (see
 * ReSTIR_PT_target_function_bsdf_approximation_encode_pixel_lobe() and ReSTIR_PT_target_function_bsdf_approximation_encode_sample_lobe())
 *
 * INVARIANT: for every sample and every pixel, on the cheap path and on the fallback of the center pixel, the approximation is > 0 exactly when the
 * target function is > 0, and the probes and the own terms use the same
 * function of (sample, pixel). The group-wise MIS weights then stay a partition of unity and the spatial reuse stays unbiased, whatever the approximation
 * values are on that support.
 * Exception: a metal lobe with F0 = 0 (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD) is zero on a slightly wider cone than the
 * BSDF at the pixels of the reuse domain and > 0 on that cone at the center pixel, which is what the unbiasedness needs (see below).
 *
 * The unbiasedness only needs part of that invariant. For every path y of the center pixel with a non-zero integrand, the MIS weights of the pixels that
 * can produce y must sum to 1, with each term a single function of (sample, pixel) in the own terms and in the probes:
 *	- a pixel j of the reuse domain (probes, own term of a neighbor's sample at its pixel) must be zero where its target function is: a positive term where
 *	  the pixel cannot produce y takes a share of the weights that no sample ever brings. A zero term where the target function is > 0 only gives a zero
 *	  weight to the samples of that pixel, the other pixels then share the whole weight
 *	- the center pixel term (a neighbor's sample and the canonical sample at the center pixel, also the resampling target function) must be > 0 wherever
 *	  the integrand of the center pixel is, so that the denominators of the weights are > 0. A positive value where the integrand is zero is harmless:
 *	  such a path contributes zero whatever its weight
 * The approximation at the pixels of the domain (ReSTIR_PT_evaluate_target_function_at_pixel() with 'atNeighborPixel') is therefore zero on the fallback,
 * without evaluating the BSDFs. Only the center pixel evaluates the fallback. It is also zero for a sample that took a perfectly smooth lobe, which these
 * pixels cannot produce off its delta peak: at its reconnection vertex (ReSTIR_PT_target_function_bsdf_approximation_domain_pixel_delta_lobe()) or at the
 * visible point of the pixel that produced it (ReSTIR_PT_target_function_bsdf_approximation_visible_point_delta_lobe(), tested by the kernels)
 *
 * With ReSTIR_PT_UnionDomainCheapCenterFallback, the fallback of the center pixel is a stand-in built from the analytic lobes of the pair
 * (ReSTIR_PT_target_function_bsdf_approximation_center_fallback_stand_in()), always > 0: no BSDF is evaluated at all. The center pixel terms then keep
 * what the unbiasedness needs (> 0 wherever the integrand of the center pixel is, the same function of (sample, pixel) in the own terms and in the probes)
 * but can be > 0 where the target function is zero.
 *
 * The flags below (pixel flags in the padding byte of GBufferDevice::shading_normals, written by CameraRays; sample flags in
 * ReSTIRPTReservoirSample::target_function_bsdf_approximation_flags) select the "cheap path" for a pair (sample, pixel): both the pixel material and the
 * reconnection vertex material are in an analytic class whose BSDF is strictly positive for every pair of directions above the shading normal with cosines
 *above RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD (the support of the target function is then decided by the geometry alone).
 *
 * The approximation is then:
 *	- Lambertian BSDF: the cosine at the pixel, zero when the pixel is below the shading normal of the reconnection vertex
 *	- principled BSDF: the analytic lobe value at the pixel (one 8-byte record per pixel, GBufferDevice::target_function_bsdf_approximation_lobe_records)
 * times the analytic lobe value at the reconnection vertex (stored in the sample), 1 for DI samples. No material fetch, no BSDF evaluation
 *	- other BSDF models: no material is in the analytic class
 *
 * Every other pair takes the "fallback": the full target function evaluation, the value is then the full target function divided by the luminance of the
 * radiance of the sample (principled) or the cosine at the pixel on the support of the full target function (Lambertian). The fallback is zero at the
 * pixels of the reuse domain other than the center pixel (see the invariant above).
 *
 * The analytic classes and lobes MIRROR THE ZERO CASES AND THE VALUES OF THE BSDF CODE BELOW. Any change to one of these functions or kernel options must
 * be checked against ReSTIR_PT_target_function_bsdf_approximation_material_class(), ReSTIR_PT_target_function_bsdf_approximation_lobe_from_material(),
 * ReSTIR_PT_target_function_bsdf_approximation_lobe_value() and ReSTIR_PT_target_function_bsdf_approximation_delta_peak_possible() (an approximation
 * that is zero where the target function is not, or the opposite, biases the spatial reuse):
 *	- lambertian_brdf_eval()
 *	- principled_bsdf_eval(), internal_eval_glossy_base(), internal_eval_specular_layer()
 *	- principled_specular_eval(), principled_specular_fresnel(), principled_specular_compute_darkening()
 *	- get_principled_energy_compensation_glossy_base()
 *	- internal_eval_metal_layer(), principled_metallic_eval(), principled_metallic_fresnel()
 *	- torrance_sparrow_GGX_eval_reflect_single(), torrace_sparrow_GGX_multiple_scattering_invariance_eval_reflect()
 *	- DeviceUnpackedPrincipledFullMaterial::is_specular_delta_reflection_sampled()
 *	- compute_principled_lobe_weights()
 *	- kernel options: BSDFKernelModel, PrincipledBSDFDiffuseLobe, PrincipledBSDFDeltaDistributionEvaluationOptimization, PrincipledBSDFDoEnergyCompensation,
 *	  PrincipledBSDFDoSpecularEnergyCompensation, PrincipledBSDFDoMetallicEnergyCompensation, PrincipledBSDFEnergyCompensationMode
 *
 * Analytic classes of the principled BSDF:
 *	- dielectric: opaque dielectric without coat, sheen or thin film (metallic, specular and diffuse transmission 0), ior >= 1, specular in [0, 1], base
 *	  color > 0 on the three channels, anisotropy 0, Lambertian diffuse lobe, perfectly smooth or not. A base color with a zero channel is allowed when the
 *	  specular lobe alone is strictly positive (ReSTIR_PT_target_function_bsdf_approximation_strictly_positive_glossy_base())
 *	- metal: metallic 1, no second roughness, no retro reflection, no coat / sheen / thin film / transmission and, when not perfectly smooth, anisotropy 0,
 *	  F82 = F90 = (1, 1, 1), F90 falloff exponent 5 and every base color channel >= 1e-6 (the metal Fresnel is then Schlick with F0 = base color) or
 *	  every base color channel < 1e-6 (the lobe then takes F0 = 0, see RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD)
 *	- metallic blend: metallic in (0, 1), the conditions of the dielectric class, no second roughness, no retro reflection and, when not perfectly smooth,
 *	  the default metal Fresnel of the metal class. Its lobe has the metal form, see ReSTIR_PT_target_function_bsdf_approximation_lobe_from_material()
 *	- smooth transmissive dielectric (reconnection vertices only): perfectly smooth, metallic 0, specular transmission t in (0, 1], no diffuse transmission,
 *	  coat, sheen, thin film, dispersion or thin walled interface, ior >= 1, specular in [0, 1], Lambertian diffuse lobe and, for t < 1, base color > 0 on
 *	  the three channels. See ReSTIR_PT_target_function_bsdf_approximation_smooth_transmissive_class() for its lobe and its zero cases
 *
 * Lobe value at a pair of directions (V, L) around the shading normal n, NoV and NoL above RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD:
 *
 *		value = NoL * [specular_scale * F(LoH) D(H) G2 / (4 NoV NoL)
 *					   + unattenuated_diffuse
 *					   + fresnel_attenuated_diffuse * (1 - F_d(NoL)) * (reconnection side: (1 - F_d(NoV)), pixel side: 1)]
 *
 * with the isotropic GGX D and Smith G2 of the code (alpha = roughness^2), F = full_fresnel_dielectric(., ior) (dielectric) or the Schlick luminance
 * lumF0 + (1 - lumF0) (1 - LoH)^5 (metal). The three coefficients are the fields of ReSTIRPTTargetFunctionBSDFApproximationLobe:
 *	- specular_scale: weight of the GGX specular lobe
 *	- unattenuated_diffuse: diffuse light that does not cross the specular layer (the (1 - s) part of the lerp of the layers throughput)
 *	- fresnel_attenuated_diffuse: diffuse light that crosses the specular layer twice, attenuated by its Fresnel transmissions (1 - F_d) on the way in and
 *	  on the way out
 *
 * Pixel side (V fixed, folded): specular_scale = s lum(tint), unattenuated_diffuse = lum(base) (1 - s) / pi,
 * fresnel_attenuated_diffuse = lum(base darkening) s (1 - F_d(NoV)) / pi. Reconnection side (L fixed): the same without the (1 - F_d(NoV)) factor.
 *
 * The glossy base energy compensation of the BSDF (a division by E(NoV), get_principled_energy_compensation_glossy_base()) is not in the lobes: it
 * scales the BSDF of a pixel by one smooth factor, which leaves the MIS weights almost unchanged (no measurable variance difference with or without
 * it), and it is a 3D texture lookup per lobe
 * Metal: specular_scale = 1, unattenuated_diffuse = fresnel_attenuated_diffuse = 0.
 *
 * A perfectly smooth lobe has specular_scale = 0 (its value is 0 off the delta peak), a pair whose directions may hit the delta peak goes to the fallback
 * (ReSTIR_PT_target_function_bsdf_approximation_delta_peak_possible())
 */

// Bit 0 of the pixel flags and of the sample flags: the material is in an analytic class (and the other conditions of
// ReSTIR_PT_target_function_bsdf_approximation_pixel_flags() / ReSTIR_PT_target_function_bsdf_approximation_sample_flags() hold)
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG 1u
// Bit 1 of the pixel flags and of the sample flags: the analytic lobe is perfectly smooth (its delta peak can return the delta value)
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG 2u

// The cosines of the cheap path (NoV and NoL at both BSDFs) must be above this threshold, smaller positive cosines go to the fallback. 0 for the Lambertian
// BRDF (exact zero test), 1.0e-3 for the principled BSDF (keeps the Fresnel transmission of the specular layer away from its float rounding to 0 at grazing
// angles)
#if BSDFKernelModel == BSDF_PRINCIPLED
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD 1.0e-3f
#else
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD 0.0f
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

// Analytic classes of the materials, see the top of this file
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE				   0
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_DIELECTRIC		   1
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_METAL			   2
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_METALLIC_BLEND	   3
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_SMOOTH_TRANSMISSIVE 4

// Alpha byte of the reconnection-side lobe of a sample (ReSTIRPTReservoirSample::target_function_bsdf_approximation_lobe_alpha) whose reconnection vertex
// is in the smooth transmissive class. A perfectly smooth lobe has no specular term and never reads its alpha, and its alpha code is 0 otherwise
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_TRANSMISSIVE_ALPHA_CODE 0xFFu

#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
// Trailing parameter and argument of ReSTIR_PT_target_function_bsdf_approximation_decision() and of the delta peak test it calls: the G-buffer pixel of
// the shading point, whose view origin is not the camera on a mirror G-buffer of the delta replay shift (GBufferDevice::get_view_origin()). Nothing
// without the shift
#define RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_PARAMETER				   , int pixel_index
#define RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_ARGUMENT(pixel_index_value) , pixel_index_value
#else
#define RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_PARAMETER
#define RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_ARGUMENT(pixel_index_value)
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE

// Decisions of ReSTIR_PT_target_function_bsdf_approximation_decision() for a pair (sample, pixel)
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_FALLBACK	0
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CHEAP_PATH 1
// Cheap path with a zero approximation: the pixel is below the shading normal of an opaque reconnection vertex
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO 2

// The cheap path is left for the fallback when the light direction is within this cosine of the mirror direction of a perfectly smooth lobe that can
// return its delta value (wider than MaterialConstants::DELTA_DISTRIBUTION_ALIGNEMENT_THRESHOLD = 0.99999 of the code, world space here against the local
// frame of the code)
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_ALIGNMENT_THRESHOLD 0.9999f
// Incident light infos for which DeviceUnpackedPrincipledFullMaterial::is_specular_delta_reflection_sampled() can answer SPECULAR_PEAK_SAMPLED for a
// perfectly smooth base roughness: glass reflection, first / second metal, retro reflection, coat, specular (all of them, whatever the lobe evaluated)
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS                                                                                       \
	(BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_COAT_LOBE | BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_FIRST_METAL_LOBE |                    \
	 BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SECOND_METAL_LOBE | BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_RETRO_REFLECTION_LOBE |       \
	 BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_SPECULAR_LOBE | BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_GLASS_REFLECT_LOBE)

/**
 * Incident light information at the visible point of a sample evaluated at the center pixel of the union domain reuse when the sample comes from a
 * neighbor: without the lobes that can trigger a delta peak (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS), which become NO_INFO.
 *
 * DeviceUnpackedPrincipledFullMaterial::is_specular_delta_reflection_sampled() answers SPECULAR_PEAK_SAMPLED for these lobes as soon as the lobe of
 * the material that EVALUATES the sample is perfectly smooth, whatever the roughness of the lobe that sampled the direction at the neighbor. A
 * perfectly smooth lobe of the center pixel then returns its delta value for every direction within
 * MaterialConstants::DELTA_DISTRIBUTION_ALIGNEMENT_THRESHOLD of its mirror direction. A reconnection shift moves the direction of the neighbor's
 * sample continuously: the shifted sample is never on the delta peak of the center pixel, and a delta value there is not part of the integrand of
 * the center pixel. It would also not be compensated by the MIS weights: the center term of the weight of the neighbor's sample holds the same
 * delta value, so the weight only cancels it and the neighbor's sample (for example a sample of a rough specular lobe of a neighbor that lands near
 * the mirror direction of a perfectly smooth center pixel) brings its whole contribution on top of the center pixel's own delta sample.
 *
 * Without that information, the perfectly smooth lobes of the center pixel evaluate to zero for the neighbor's sample and the other lobes are
 * unchanged. NO_INFO keeps the volume state of a reflection lobe (ReSTIR_PT_update_volume_state_for_sample_point()). The pixels of the reuse domain
 * other than the center pixel keep the incident light information of the samples: their values for a pair that may take a delta peak are zero (see
 * the top of this file)
 */
HIPRT_DEVICE BSDFIncidentLightInfo ReSTIR_PT_target_function_neighbor_sample_incident_light_info(BSDFIncidentLightInfo incident_light_info)
{
	return static_cast<BSDFIncidentLightInfo>(incident_light_info & ~RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS);
}

// The principled approximation values are floored at this value where the target function is known to be > 0 so that their support stays exact
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR 1.0e-30f

// Metal lobe with F0 = 0 (metal class with every base color channel < 1e-6): adobe_f82_tint_fresnel() returns 0 when the Schlick term of every channel is
// below 1e-8, which for F0 < 1e-8 happens on the cone (1 - LoH)^5 < 1e-8 around the direction L = V, not only at LoH = 1. The Schlick weight
// (1 - LoH)^5 of the lobe is set to zero below this threshold at the pixels of the reuse domain, which must be zero wherever the target function is: twice
// the threshold of the code keeps a margin over the different floating point evaluations of LoH (15 % on 1 - LoH). The center pixel, which must be > 0
// wherever the integrand is, floors it at RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR instead. Off that cone, the lobe is the Fresnel of the
// code. Every metal lobe whose decoded F0 is 0 takes these rules: a lobe whose quantized F0 rounded to 0 then loses a little of its support at the pixels
// of the domain, which is harmless
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD 2.0e-8f
// The cosine of the Lambertian own terms is floored at this value where the target function is known to be > 0 (a stored target function evaluated with a
// cosine that rounds to 0 here)
#define RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_FLOOR 1.0e-8f

/**
 * Analytic lobe of a material (quantized or not), see the top of this file. 'fresnel_parameter' is the ior of a dielectric, the luminance of F0 of a metal
 */
struct ReSTIRPTTargetFunctionBSDFApproximationLobe
{
	float specular_scale			 = 0.0f;
	float unattenuated_diffuse		 = 0.0f;
	float fresnel_attenuated_diffuse = 0.0f;
	float alpha						 = 1.0f;
	float fresnel_parameter			 = 1.0f;
	bool metal						 = false;
};

/**
 * Whether the union domain reuse can take the cheap path of the approximation for this render: the spatial reuse takes the union domain path of ReSTIR PT
 * (and, with the principled BSDF, the lobe records are allocated). CameraRays and the initial candidates only write the flags and the lobes when this is
 * true, they stay zero otherwise
 *
 * The union domain spatial reuse kernel does not call this function: it is only launched when the spatial reuse takes the union domain path. Without the
 * flags and the lobes (this function returned false when they were written), no pair (sample, pixel) is on the cheap path: every pair takes the fallback
 * and the lobe records are not read
 */
HIPRT_DEVICE bool ReSTIR_PT_target_function_bsdf_approximation_enabled(const HIPRTRenderData& render_data)
{
#if PathSamplingStrategyIsReSTIRPT
	bool enabled = render_data.render_settings.restir_pt_settings.do_spmis_union_domain_reuse(ReSTIR_PT_MISWeightsType);

#if BSDFKernelModel == BSDF_PRINCIPLED
	enabled = enabled && render_data.g_buffer.target_function_bsdf_approximation_lobe_records != nullptr;
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

	return enabled;
#else
	return false;
#endif // #if PathSamplingStrategyIsReSTIRPT
}

/**
 * Whether the glossy base of the principled BSDF of 'material' (internal_eval_glossy_base(): specular layer over the diffuse layer) is strictly positive for
 * every pair of directions above the shading normal with cosines above RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD, outside of the
 * object (volume state checked by the callers, no refraction): an opaque dielectric base without coat, sheen or thin film.
 *
 * The diffuse layer (Lambertian, PrincipledBSDFDiffuseLobe) is then base_color / pi times its diffuse weight (1 - metallic, no transmission) times the layers
 * throughput of the specular layer only, lerp(1, (1 - F(NoL)) (1 - F(NoV)) darkening, specular): >= 1 - specular for specular < 1, and > 0 for specular = 1
 * because the dielectric Fresnel of an IOR >= 1 (the relative IOR of the specular layer without a coat is the material IOR) stays below 1 above the cosine
 * threshold.
 *
 * The specular GGX lobe adds a non-negative term, the glossy base energy compensation divides by a positive LUT value, the clearcoat compensation is 1
 * without a coat
 *
 * With a zero channel in the base color (a black dielectric), the diffuse layer is zero on that channel and the specular GGX lobe must be strictly positive
 * on its own: not perfectly smooth, Fresnel of an IOR > 1 (> 0 at every angle) and a specular tint > 0 on every channel. The lobe of the approximation then
 * has its specular term only (zero diffuse coefficients), as the BSDF
 *
 * Forced inline: out of line, the material passed by reference would live in scratch memory in the initial candidates kernels, and every field read here
 * would be a scratch load
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_target_function_bsdf_approximation_strictly_positive_glossy_base(
	const DeviceUnpackedPrincipledFullMaterial& material)
{
#if PrincipledBSDFDiffuseLobe != PRINCIPLED_DIFFUSE_LOBE_LAMBERTIAN
	return false;
#endif // #if PrincipledBSDFDiffuseLobe != PRINCIPLED_DIFFUSE_LOBE_LAMBERTIAN

	if (material.coat != 0.0f || material.sheen != 0.0f)
		return false;

	if (material.specular_transmission != 0.0f || material.diffuse_transmission != 0.0f || material.thin_film != 0.0f)
		return false;

	if (material.ior < 1.0f || material.specular < 0.0f || material.specular > 1.0f || material.anisotropy != 0.0f)
		return false;

	if (material.base_color.r > 0.0f && material.base_color.g > 0.0f && material.base_color.b > 0.0f)
		return true;

	// A base color with a zero channel (a black dielectric): the specular GGX lobe alone is strictly positive on every channel when it is not perfectly
	// smooth (0 off its peak otherwise), its Fresnel is > 0 (ior > 1) and the tint of internal_eval_specular_layer() is > 0 on every channel
	ColorRGB32F specular_tint	= hippt::lerp(ColorRGB32F(1.0f), material.specular_tint * material.specular_color, material.specular);
	bool positive_specular_tint = specular_tint.r > 0.0f && specular_tint.g > 0.0f && specular_tint.b > 0.0f;

	return !MaterialUtils::is_perfectly_smooth(material.roughness) && material.specular > 0.0f && material.ior > 1.0f && positive_specular_tint;
}

/**
 * Whether the perfectly smooth 'material' with a specular transmission is in the smooth transmissive class (reconnection vertices only).
 *
 * The volume state of the BSDF evaluation at the reconnection vertex is outside of the object: the pixel is outside of every object (pixel flags), the
 * sample did not refract at the visible point (sample flags) and the reconnection vertex is seen from above its shading normal, so its material is pushed
 * on an empty interior stack. compute_principled_lobe_weights() then gives the weights glass = t, specular = (1 - t) s and diffuse = (1 - t), and the
 * glossy base is linear in its two weights (internal_eval_glossy_base(), the throughput lerp of the specular layer reads the material specular): the BSDF
 * is t x glass lobe + (1 - t) x the glossy base of the dielectric class.
 *
 * With the light direction above the shading normal (sample flags):
 *	- view direction above the shading normal: the glass lobe reflects and is perfectly smooth, 0 off its peak, and its peak (glass reflection incident
 *	  light info) takes the fallback. The approximation is the dielectric lobe scaled by 1 - t, strictly positive for t < 1, zero for t = 1
 *	- view direction below the shading normal: the glass lobe refracts, its peak can be anywhere the relative ior puts it. The pair takes the fallback
 *	  (ReSTIR_PT_target_function_bsdf_approximation_sample_transmissive()) instead of the zero of an opaque reconnection vertex
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_target_function_bsdf_approximation_smooth_transmissive_class(const DeviceUnpackedPrincipledFullMaterial& material)
{
#if PrincipledBSDFDiffuseLobe != PRINCIPLED_DIFFUSE_LOBE_LAMBERTIAN
	return false;
#endif // #if PrincipledBSDFDiffuseLobe != PRINCIPLED_DIFFUSE_LOBE_LAMBERTIAN

	if (material.specular_transmission <= 0.0f || material.specular_transmission > 1.0f || material.diffuse_transmission != 0.0f)
		return false;

	if (material.coat != 0.0f || material.sheen != 0.0f || material.thin_film != 0.0f || material.dispersion_scale != 0.0f || material.thin_walled)
		return false;

	if (material.ior < 1.0f || material.specular < 0.0f || material.specular > 1.0f)
		return false;

	if (PrincipledBSDFDoMicrofacetRegularization == KERNEL_OPTION_TRUE)
		// The regularization roughens the smooth glass lobe of principled_glass_eval()
		return false;

	if (material.specular_transmission == 1.0f)
		// No glossy base
		return true;

	return material.base_color.r > 0.0f && material.base_color.g > 0.0f && material.base_color.b > 0.0f;
}

/**
 * Analytic class of 'material' (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE when it is not in one) and whether its lobe is perfectly smooth
 * ('out_smooth_lobe', only meaningful for a class). Mirrors the zero cases of the BSDF model compiled in, see the top of this file.
 *
 * 'reconnection_vertex': the material is the one of a reconnection vertex, the smooth transmissive class is then allowed
 */
HIPRT_DEVICE int ReSTIR_PT_target_function_bsdf_approximation_material_class(const DeviceUnpackedPrincipledFullMaterial& material,
																			 bool reconnection_vertex,
																			 bool& out_smooth_lobe)
{
	out_smooth_lobe = false;

#if BSDFKernelModel == BSDF_LAMBERTIAN
	// lambertian_brdf_eval(): 0 if NoV <= 0 or NoL <= 0, base_color / pi otherwise
	bool positive_base_color = material.base_color.r > 0.0f && material.base_color.g > 0.0f && material.base_color.b > 0.0f;

	return positive_base_color ? RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_DIELECTRIC : RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;
#elif BSDFKernelModel == BSDF_PRINCIPLED
	bool smooth_lobe = MaterialUtils::is_perfectly_smooth(material.roughness);
	if (smooth_lobe && PrincipledBSDFDeltaDistributionEvaluationOptimization != KERNEL_OPTION_TRUE)
		// The perfectly smooth lobes are then evaluated as GGX lobes with a tiny alpha, not handled
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

	if (material.metallic == 0.0f)
	{
		if (reconnection_vertex && smooth_lobe && material.specular_transmission != 0.0f)
		{
			if (!ReSTIR_PT_target_function_bsdf_approximation_smooth_transmissive_class(material))
				return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

			out_smooth_lobe = true;

			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_SMOOTH_TRANSMISSIVE;
		}

		if (!ReSTIR_PT_target_function_bsdf_approximation_strictly_positive_glossy_base(material))
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

		out_smooth_lobe = smooth_lobe;

		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_DIELECTRIC;
	}

	// The metal class (metallic 1) and the metallic blend class (metallic in (0, 1)) share the conditions of the metal layer below
	if (material.metallic < 0.0f || material.metallic > 1.0f || material.second_roughness_weight != 0.0f || material.retro_reflection != 0.0f)
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

	if (material.coat != 0.0f || material.sheen != 0.0f || material.thin_film != 0.0f)
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

	// Zero weights for metallic = 1 in compute_principled_lobe_weights(), excluded anyway (volume state of the target function). A metallic blend with a
	// transmission lobe has no analytic lobe
	if (material.specular_transmission != 0.0f || material.diffuse_transmission != 0.0f)
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

	if (!smooth_lobe)
	{
		if (material.anisotropy != 0.0f)
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

		bool default_fresnel = material.metallic_F82.r == 1.0f && material.metallic_F82.g == 1.0f && material.metallic_F82.b == 1.0f &&
							   material.metallic_F90.r == 1.0f && material.metallic_F90.g == 1.0f && material.metallic_F90.b == 1.0f &&
							   material.metallic_F90_falloff_exponent == 5.0f;
		if (!default_fresnel)
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

		// Mixed channels are left out: at LoH = 1, the Fresnel of a channel below 1e-6 is its tiny F0 while the luminance of F0 keeps the lobe positive,
		// and a radiance on that channel alone would give a zero target function. Every channel < 1e-6 takes the lobe with F0 = 0
		// (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD)
		bool positive_base_color = material.base_color.r >= 1.0e-6f && material.base_color.g >= 1.0e-6f && material.base_color.b >= 1.0e-6f;
		bool zero_base_color	 = material.base_color.r < 1.0e-6f && material.base_color.g < 1.0e-6f && material.base_color.b < 1.0e-6f;
		if (!positive_base_color && !zero_base_color)
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;
	}

	out_smooth_lobe = smooth_lobe;

	if (material.metallic == 1.0f)
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_METAL;

	// Blend of the metal layer (weight metallic) and of the glossy base (specular weight (1 - metallic) specular, diffuse weight 1 - metallic) in
	// compute_principled_lobe_weights(): the glossy base alone is strictly positive under the conditions of the dielectric class, scaled by
	// 1 - metallic > 0, and the metal layer adds a non-negative term (Schlick Fresnel of a base color > 0, or 0 off the peak of a perfectly smooth
	// lobe). The metal conditions above only keep its value close to the Schlick lobe of the approximation
	if (!ReSTIR_PT_target_function_bsdf_approximation_strictly_positive_glossy_base(material))
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;

	return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_METALLIC_BLEND;
#else
	return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE;
#endif // #if BSDFKernelModel == BSDF_LAMBERTIAN
}

/**
 * Unquantized lobe of 'material' (class 'material_class'). 'pixel_side': V is the view direction of the pixel with cosine 'view_cosine', the (1 - F_d(NoV))
 * factor is folded in. Only used with the principled BSDF
 */
HIPRT_DEVICE ReSTIRPTTargetFunctionBSDFApproximationLobe ReSTIR_PT_target_function_bsdf_approximation_lobe_from_material(
	const DeviceUnpackedPrincipledFullMaterial& material, int material_class, bool smooth_lobe, bool pixel_side, float view_cosine)
{
	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe;

#if BSDFKernelModel == BSDF_PRINCIPLED
	lobe.alpha = hippt::clamp(0.0f, 1.0f, material.roughness * material.roughness);

	if (material_class == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_METAL)
	{
		lobe.metal			   = true;
		lobe.fresnel_parameter = material.base_color.luminance();
		// Every channel < 1e-6 (see the metal class): F0 = 0
		if (material.base_color.max_component() < 1.0e-6f)
			lobe.fresnel_parameter = 0.0f;

		if (!smooth_lobe)
			lobe.specular_scale = 1.0f;

		return lobe;
	}

	// Dielectric glossy base: specular weight s, diffuse weight 1. Without a coat, the relative ior of the specular layer is the material ior
	float specular		   = material.specular;
	lobe.fresnel_parameter = material.ior;

	ColorRGB32F tint = hippt::lerp(ColorRGB32F(1.0f), material.specular_tint * material.specular_color, specular);

	if (!smooth_lobe)
		lobe.specular_scale = specular * tint.luminance();

	ColorRGB32F darkening			= principled_specular_compute_darkening(material, material.ior, 0.0f);
	lobe.unattenuated_diffuse		= material.base_color.luminance() * (1.0f - specular) * hippt::M_INV_PI;
	lobe.fresnel_attenuated_diffuse = (material.base_color * darkening).luminance() * specular * hippt::M_INV_PI;

	if (pixel_side)
		lobe.fresnel_attenuated_diffuse *= 1.0f - full_fresnel_dielectric(view_cosine, material.ior);

	if (material_class == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_SMOOTH_TRANSMISSIVE)
	{
		// t x the perfectly smooth glass lobe (0 off its peak) + (1 - t) x the glossy base above, see
		// ReSTIR_PT_target_function_bsdf_approximation_smooth_transmissive_class(). The smooth lobe has no specular term
		float glossy_base_weight = 1.0f - material.specular_transmission;

		lobe.unattenuated_diffuse *= glossy_base_weight;
		lobe.fresnel_attenuated_diffuse *= glossy_base_weight;
	}

	if (material_class == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_METALLIC_BLEND)
	{
		// principled_bsdf_eval() is m metal(V, L) + (1 - m) glossy_base(V, L) / E with m the metallic weight (E not modeled, see the top of this file):
		// the glossy base lobe above scaled by 1 - m, plus the metal lobe scaled by m. Both specular lobes share the roughness and the GGX D and G2
		// terms, so the specular part is D G2 / (4 NoV NoL) times
		//
		//		dielectric_specular_scale F_d(LoH) + m F_m(LoH)
		//
		// with dielectric_specular_scale = (1 - m) specular_scale of the glossy base and F_m the Schlick Fresnel with F0_m = lum(base). With F_d replaced
		// by the Schlick Fresnel of F0_d = ((ior - 1) / (ior + 1))^2, that sum is exactly (dielectric_specular_scale + m) times the Schlick Fresnel of
		// F0 = (dielectric_specular_scale F0_d + m F0_m) / (dielectric_specular_scale + m): the metal form of the lobe
		float metallic		= material.metallic;
		float dielectric_F0 = hippt::square((material.ior - 1.0f) / (material.ior + 1.0f));
		float metal_F0		= material.base_color.luminance();

		float dielectric_specular_scale = (1.0f - metallic) * lobe.specular_scale;
		float specular_scale			= dielectric_specular_scale + metallic;

		lobe.metal = true;
		// A perfectly smooth lobe has no specular term and keeps the Fresnel of the metal (never read)
		lobe.fresnel_parameter = metal_F0;
		if (!smooth_lobe)
		{
			lobe.specular_scale	   = specular_scale;
			lobe.fresnel_parameter = (dielectric_specular_scale * dielectric_F0 + metallic * metal_F0) / specular_scale;
		}

		// The metal form has no Fresnel transmission term: unattenuated_diffuse holds the whole diffuse term. The (1 - F_d) factors of
		// fresnel_attenuated_diffuse not folded above are replaced by their cosine-weighted hemispherical average with the Schlick Fresnel,
		// 1 - F0_d - (1 - F0_d) / 21: (1 - F_d(NoL)) on both sides, (1 - F_d(NoV)) on the reconnection side. unattenuated_diffuse > 0 (positive base
		// color, 1 - m > 0, transmissions > 0) keeps the approximation > 0 everywhere above the cosine threshold, as the BSDF. With a zero channel in the
		// base color, the specular term does: it is not perfectly smooth and its F0 > 0 (dielectric F0 of an IOR > 1, see
		// ReSTIR_PT_target_function_bsdf_approximation_strictly_positive_glossy_base())
		float average_transmission = 1.0f - dielectric_F0 - (1.0f - dielectric_F0) / 21.0f;

		float folded_transmission = average_transmission;
		if (!pixel_side)
			folded_transmission *= average_transmission;

		lobe.unattenuated_diffuse		= (1.0f - metallic) * (lobe.unattenuated_diffuse + lobe.fresnel_attenuated_diffuse * folded_transmission);
		lobe.fresnel_attenuated_diffuse = 0.0f;
	}
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

	return lobe;
}

/**
 * (sin theta, 0, cos theta) of 'direction' around 'normal' (cosine 'cosine'), the tangential part from the projection for precision near the normal. The
 * isotropic GGX functions of the code only read x^2 + y^2 and z
 */
HIPRT_DEVICE float3_t ReSTIR_PT_target_function_bsdf_approximation_isotropic_local_direction(const float3_t& direction, const float3_t& normal, float cosine)
{
	float3_t tangential = direction - cosine * normal;

	return make_float3(sqrtf(hippt::dot(tangential, tangential)), 0.0f, cosine);
}

/**
 * Value of a lobe at a pair of directions (see the top of this file). 'view_cosine' and 'light_cosine' are > 0. 'reconnection_side': the
 * (1 - F_d(NoV)) factor is evaluated here instead of being folded in the lobe. 'domain_pixel': the value is a term of a pixel of the reuse domain other
 * than the center pixel, which only changes a metal lobe with F0 = 0 (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD)
 */
HIPRT_DEVICE float ReSTIR_PT_target_function_bsdf_approximation_lobe_value(const HIPRTRenderData& render_data,
																		   const ReSTIRPTTargetFunctionBSDFApproximationLobe& lobe,
																		   const float3_t& shading_normal,
																		   const float3_t& view_direction,
																		   const float3_t& light_direction,
																		   float view_cosine,
																		   float light_cosine,
																		   bool reconnection_side,
																		   bool domain_pixel)
{
	float value = lobe.unattenuated_diffuse;

#if BSDFKernelModel == BSDF_PRINCIPLED
	if (lobe.specular_scale > 0.0f)
	{
		float3_t half_vector	= hippt::normalize(view_direction + light_direction);
		float half_cosine		= hippt::dot(shading_normal, half_vector);
		float light_half_cosine = hippt::dot(light_direction, half_vector);

		float alpha = lobe.alpha;
		float distribution =
			GGX_anisotropic(alpha, alpha, ReSTIR_PT_target_function_bsdf_approximation_isotropic_local_direction(half_vector, shading_normal, half_cosine));

		float lambda_view =
			G1_Smith_lambda(alpha, alpha, ReSTIR_PT_target_function_bsdf_approximation_isotropic_local_direction(view_direction, shading_normal, view_cosine));
		float lambda_light = G1_Smith_lambda(
			alpha, alpha, ReSTIR_PT_target_function_bsdf_approximation_isotropic_local_direction(light_direction, shading_normal, light_cosine));

		float masking_shadowing;
		if (render_data.bsdfs_data.GGX_masking_shadowing == GGXMaskingShadowingFlavor::HeightUncorrelated)
			masking_shadowing = 1.0f / ((1.0f + lambda_view) * (1.0f + lambda_light));
		else
			masking_shadowing = 1.0f / (1.0f + lambda_view + lambda_light);

		float fresnel;
		if (lobe.metal)
		{
			float schlick_weight = hippt::pow_5(1.0f - hippt::clamp(1.0e-8f, 1.0f, light_half_cosine));

			// adobe_f82_tint_fresnel() with F82 = F90 = 1 and exponent 5: Schlick, linear in F0 (luminance of F0)
			fresnel = lobe.fresnel_parameter + (1.0f - lobe.fresnel_parameter) * schlick_weight;

			// F0 = 0: the Fresnel of the code is zero on a cone around L = V, see RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD
			if (lobe.fresnel_parameter == 0.0f)
			{
				if (domain_pixel)
					fresnel = schlick_weight < RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO_F0_SCHLICK_THRESHOLD ? 0.0f : schlick_weight;
				else
					fresnel = hippt::max(schlick_weight, RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR);
			}
		}
		else
			fresnel = full_fresnel_dielectric(light_half_cosine, lobe.fresnel_parameter);

		float clamped_view_cosine  = hippt::max(GGX_DOT_PRODUCTS_CLAMP, view_cosine);
		float clamped_light_cosine = hippt::max(GGX_DOT_PRODUCTS_CLAMP, light_cosine);

		value += lobe.specular_scale * fresnel * distribution * masking_shadowing / (4.0f * clamped_view_cosine * clamped_light_cosine);
	}

	if (lobe.fresnel_attenuated_diffuse > 0.0f)
	{
		float transmission = 1.0f - full_fresnel_dielectric(light_cosine, lobe.fresnel_parameter);
		if (reconnection_side)
			transmission *= 1.0f - full_fresnel_dielectric(view_cosine, lobe.fresnel_parameter);

		value += lobe.fresnel_attenuated_diffuse * transmission;
	}
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

	return light_cosine * value;
}

/**
 * True when a perfectly smooth lobe can return its delta value for this incident light info and pair of directions: the pair is then left for the
 * fallback. 'view_direction' and 'light_direction' point away from the surface
 */
HIPRT_DEVICE bool ReSTIR_PT_target_function_bsdf_approximation_delta_peak_possible(BSDFIncidentLightInfo incident_light_info,
																				   const float3_t& view_direction,
																				   const float3_t& shading_normal,
																				   const float3_t& light_direction)
{
	if ((incident_light_info & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS) == 0)
		return false;

	return hippt::dot(reflect_ray(view_direction, shading_normal), light_direction) >= RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_ALIGNMENT_THRESHOLD;
}

/**
 * 'bits'-bit unorm code of 'value' in [0, 1], rounded to the nearest or up
 */
HIPRT_DEVICE unsigned int ReSTIR_PT_target_function_bsdf_approximation_quantize(float value, unsigned int bits, bool round_up)
{
	float maximum_code = static_cast<float>((1u << bits) - 1u);
	float scaled	   = hippt::clamp(0.0f, maximum_code, value * maximum_code);

	return static_cast<unsigned int>(round_up ? ceilf(scaled) : scaled + 0.5f);
}

HIPRT_DEVICE float ReSTIR_PT_target_function_bsdf_approximation_dequantize(unsigned int code, unsigned int bits)
{
	return code / static_cast<float>((1u << bits) - 1u);
}

/**
 * 8-bit log code of alpha: alpha = 1e-4 ^ (1 - code / 255)
 */
HIPRT_DEVICE unsigned int ReSTIR_PT_target_function_bsdf_approximation_encode_alpha(float alpha)
{
	float normalized = 1.0f + log10f(hippt::max(alpha, 1.0e-4f)) * 0.25f;

	return ReSTIR_PT_target_function_bsdf_approximation_quantize(normalized, 8, false);
}

HIPRT_DEVICE float ReSTIR_PT_target_function_bsdf_approximation_decode_alpha(unsigned int code)
{
	// log2(1e-4)
	return exp2f(-13.287712379549449f * (1.0f - code * (1.0f / 255.0f)));
}

/**
 * Fresnel code: dielectric sqrt(F0) = (ior - 1) / (ior + 1) uniform on [0, 0.5], metal sqrt(lumF0) uniform on [0, 1]
 */
HIPRT_DEVICE unsigned int ReSTIR_PT_target_function_bsdf_approximation_encode_fresnel(const ReSTIRPTTargetFunctionBSDFApproximationLobe& lobe,
																					  unsigned int bits)
{
	if (lobe.metal)
		return ReSTIR_PT_target_function_bsdf_approximation_quantize(sqrtf(hippt::clamp(0.0f, 1.0f, lobe.fresnel_parameter)), bits, false);

	float F0_sqrt = (lobe.fresnel_parameter - 1.0f) / (lobe.fresnel_parameter + 1.0f);

	return ReSTIR_PT_target_function_bsdf_approximation_quantize(F0_sqrt * 2.0f, bits, false);
}

HIPRT_DEVICE float ReSTIR_PT_target_function_bsdf_approximation_decode_fresnel(unsigned int code, unsigned int bits, bool metal)
{
	float normalized = ReSTIR_PT_target_function_bsdf_approximation_dequantize(code, bits);

	if (metal)
		return normalized * normalized;

	float F0_sqrt = normalized * 0.5f;

	return (1.0f + F0_sqrt) / (1.0f - F0_sqrt);
}

/**
 * Pixel record of a lobe (layout in GBufferDevice.h). A positive specular_scale keeps a non-zero code, unattenuated_diffuse and
 * fresnel_attenuated_diffuse are rounded up: the support of the decoded lobe is the one of the unquantized lobe
 */
HIPRT_DEVICE ReSTIRPTTargetFunctionBSDFApproximationPixelLobeRecord
ReSTIR_PT_target_function_bsdf_approximation_encode_pixel_lobe(const ReSTIRPTTargetFunctionBSDFApproximationLobe& lobe)
{
	unsigned int specular_code = ReSTIR_PT_target_function_bsdf_approximation_quantize(lobe.specular_scale * 0.25f, 16, false);
	if (lobe.specular_scale > 0.0f)
		specular_code = hippt::max(specular_code, 1u);

	unsigned int unattenuated_diffuse_code		 = ReSTIR_PT_target_function_bsdf_approximation_quantize(lobe.unattenuated_diffuse, 16, true);
	unsigned int fresnel_attenuated_diffuse_code = ReSTIR_PT_target_function_bsdf_approximation_quantize(lobe.fresnel_attenuated_diffuse, 16, true);

	ReSTIRPTTargetFunctionBSDFApproximationPixelLobeRecord record;
	record.coefficients = specular_code | (unattenuated_diffuse_code << 16);
	record.parameters	= fresnel_attenuated_diffuse_code | (ReSTIR_PT_target_function_bsdf_approximation_encode_alpha(lobe.alpha) << 16) |
						(ReSTIR_PT_target_function_bsdf_approximation_encode_fresnel(lobe, 7) << 24) | (lobe.metal ? (1u << 31) : 0u);

	return record;
}

HIPRT_DEVICE ReSTIRPTTargetFunctionBSDFApproximationLobe
ReSTIR_PT_target_function_bsdf_approximation_decode_pixel_lobe(const ReSTIRPTTargetFunctionBSDFApproximationPixelLobeRecord& record)
{
	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe;
	lobe.metal						= (record.parameters >> 31) != 0;
	lobe.specular_scale				= ReSTIR_PT_target_function_bsdf_approximation_dequantize(record.coefficients & 0xFFFFu, 16) * 4.0f;
	lobe.unattenuated_diffuse		= ReSTIR_PT_target_function_bsdf_approximation_dequantize(record.coefficients >> 16, 16);
	lobe.fresnel_attenuated_diffuse = ReSTIR_PT_target_function_bsdf_approximation_dequantize(record.parameters & 0xFFFFu, 16);
	lobe.alpha						= ReSTIR_PT_target_function_bsdf_approximation_decode_alpha((record.parameters >> 16) & 0xFFu);
	lobe.fresnel_parameter			= ReSTIR_PT_target_function_bsdf_approximation_decode_fresnel((record.parameters >> 24) & 0x7Fu, 7, lobe.metal);

	return lobe;
}

/**
 * Stores the reconnection-side lobe in the lobe bytes of the sample (layout in Reservoir.h) and returns its flag byte (class bit set, smooth bit
 * 'smooth_lobe', bits 2..7 the 6-bit Fresnel code). Reconnection-side coefficients: specular_scale sqrt-coded on [0, 4] (8 bits, a positive value keeps a
 * non-zero code), unattenuated_diffuse sqrt-coded on [0, 1] (7 bits, rounded up), fresnel_attenuated_diffuse sqrt-coded on [0, 1] (8 bits, rounded up).
 *
 * 'smooth_transmissive': the lobe is the one of the smooth transmissive class, marked by its alpha byte
 * (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_TRANSMISSIVE_ALPHA_CODE)
 */
HIPRT_DEVICE unsigned char ReSTIR_PT_target_function_bsdf_approximation_encode_sample_lobe(ReSTIRPTReservoirSample& sample,
																						   const ReSTIRPTTargetFunctionBSDFApproximationLobe& lobe,
																						   bool smooth_lobe,
																						   bool smooth_transmissive)
{
	unsigned int specular_code = ReSTIR_PT_target_function_bsdf_approximation_quantize(sqrtf(hippt::clamp(0.0f, 1.0f, lobe.specular_scale * 0.25f)), 8, false);
	if (lobe.specular_scale > 0.0f)
		specular_code = hippt::max(specular_code, 1u);

	unsigned int unattenuated_diffuse_code =
		ReSTIR_PT_target_function_bsdf_approximation_quantize(sqrtf(hippt::clamp(0.0f, 1.0f, lobe.unattenuated_diffuse)), 7, true);
	unsigned int fresnel_attenuated_diffuse_code =
		ReSTIR_PT_target_function_bsdf_approximation_quantize(sqrtf(hippt::clamp(0.0f, 1.0f, lobe.fresnel_attenuated_diffuse)), 8, true);

	unsigned int alpha_code = ReSTIR_PT_target_function_bsdf_approximation_encode_alpha(lobe.alpha);
	if (smooth_transmissive)
		alpha_code = RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_TRANSMISSIVE_ALPHA_CODE;

	sample.target_function_bsdf_approximation_lobe_alpha	= static_cast<unsigned char>(alpha_code);
	sample.target_function_bsdf_approximation_lobe_specular = static_cast<unsigned char>(specular_code);
	sample.rc_vertex_shading_normal.set_padding(static_cast<unsigned char>(fresnel_attenuated_diffuse_code));
	sample.rc_vertex_geometric_normal.set_padding(static_cast<unsigned char>(unattenuated_diffuse_code | (lobe.metal ? 0x80u : 0u)));

	unsigned int flags = RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG |
						 (smooth_lobe ? RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG : 0u) |
						 (ReSTIR_PT_target_function_bsdf_approximation_encode_fresnel(lobe, 6) << 2);

	return static_cast<unsigned char>(flags);
}

HIPRT_DEVICE ReSTIRPTTargetFunctionBSDFApproximationLobe ReSTIR_PT_target_function_bsdf_approximation_decode_sample_lobe(const ReSTIRPTReservoirSample& sample)
{
	unsigned int geometric_normal_byte = sample.rc_vertex_geometric_normal.get_padding();

	float specular_normalized			  = ReSTIR_PT_target_function_bsdf_approximation_dequantize(sample.target_function_bsdf_approximation_lobe_specular, 8);
	float unattenuated_diffuse_normalized = ReSTIR_PT_target_function_bsdf_approximation_dequantize(geometric_normal_byte & 0x7Fu, 7);
	float fresnel_attenuated_diffuse_normalized = ReSTIR_PT_target_function_bsdf_approximation_dequantize(sample.rc_vertex_shading_normal.get_padding(), 8);

	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe;
	lobe.metal						= (geometric_normal_byte & 0x80u) != 0;
	lobe.specular_scale				= 4.0f * specular_normalized * specular_normalized;
	lobe.unattenuated_diffuse		= unattenuated_diffuse_normalized * unattenuated_diffuse_normalized;
	lobe.fresnel_attenuated_diffuse = fresnel_attenuated_diffuse_normalized * fresnel_attenuated_diffuse_normalized;
	lobe.alpha						= ReSTIR_PT_target_function_bsdf_approximation_decode_alpha(sample.target_function_bsdf_approximation_lobe_alpha);
	lobe.fresnel_parameter			= ReSTIR_PT_target_function_bsdf_approximation_decode_fresnel(
		 static_cast<unsigned int>(sample.target_function_bsdf_approximation_flags) >> 2, 6, lobe.metal);

	return lobe;
}

/**
 * Flags of a pixel (padding byte of GBufferDevice::shading_normals), from the values the target function reads back from the G-buffer: 'material' is the
 * unpacked G-buffer material, 'shading_normal' the unpacked G-buffer shading normal and the view direction comes from the camera position and
 * 'shading_point'.
 *
 * Class bit: the material is in an analytic class, the view direction is above the shading normal with a cosine above
 * RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD and (principled BSDF) the camera is outside of the object.
 * Smooth bit: the lobe is perfectly smooth.
 *
 * With the principled BSDF, also writes the lobe record of the pixel when the class bit is set
 */
HIPRT_DEVICE unsigned char ReSTIR_PT_target_function_bsdf_approximation_pixel_flags(const HIPRTRenderData& render_data,
																					unsigned int pixel_index,
																					const DeviceUnpackedPrincipledFullMaterial& material,
																					const float3_t& shading_point,
																					const float3_t& shading_normal,
																					int primitive_index)
{
#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
	// The camera, or the view origin of a mirror G-buffer of the delta replay shift
	float3_t view_direction = hippt::normalize(render_data.g_buffer.get_view_origin(render_data.current_camera.position, pixel_index) - shading_point);
#else
	float3_t view_direction = hippt::normalize(render_data.current_camera.position - shading_point);
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
	float view_cosine = hippt::dot(view_direction, shading_normal);

	bool smooth_lobe;

	int material_class = ReSTIR_PT_target_function_bsdf_approximation_material_class(material, false, smooth_lobe);
	if (material_class == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE ||
		view_cosine <= RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD)
		return 0;

#if BSDFKernelModel == BSDF_PRINCIPLED
	// The principled BSDF evaluates only the glass lobe from inside an object: the volume state that the target function reconstructs for this pixel must
	// be outside. No random number is used for an opaque material (no dispersion wavelength)
	Xorshift32Generator unused_random_number_generator(1);
	RayVolumeState first_hit_volume_state;
	first_hit_volume_state.reconstruct_first_hit(material, render_data.buffers.material_indices, primitive_index, unused_random_number_generator);

	if (first_hit_volume_state.inside_material)
		return 0;

	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe =
		ReSTIR_PT_target_function_bsdf_approximation_lobe_from_material(material, material_class, smooth_lobe, true, view_cosine);
	render_data.g_buffer.target_function_bsdf_approximation_lobe_records[pixel_index] = ReSTIR_PT_target_function_bsdf_approximation_encode_pixel_lobe(lobe);
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED

	return static_cast<unsigned char>(RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG |
									  (smooth_lobe ? RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG : 0u));
}

/**
 * Material part of the flags of a sample whose reconnection vertex has the material 'rc_vertex_material' (the material that the target function fetches
 * for the reconnection vertex), and with the principled BSDF the reconnection-side lobe of the sample. Written when the reconnection vertex is recorded,
 * completed by ReSTIR_PT_target_function_bsdf_approximation_sample_flags() once the sample is final
 */
HIPRT_DEVICE void ReSTIR_PT_target_function_bsdf_approximation_fill_rc_vertex(const HIPRTRenderData& render_data,
																			  const DeviceUnpackedPrincipledFullMaterial& rc_vertex_material,
																			  ReSTIRPTReservoirSample& sample)
{
	bool smooth_lobe;

	int material_class = ReSTIR_PT_target_function_bsdf_approximation_material_class(rc_vertex_material, true, smooth_lobe);
	if (material_class == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_NONE)
	{
		sample.target_function_bsdf_approximation_flags = 0;

		return;
	}

#if BSDFKernelModel == BSDF_PRINCIPLED
	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe =
		ReSTIR_PT_target_function_bsdf_approximation_lobe_from_material(rc_vertex_material, material_class, smooth_lobe, false, 0.0f);

	sample.target_function_bsdf_approximation_flags = ReSTIR_PT_target_function_bsdf_approximation_encode_sample_lobe(
		sample, lobe, smooth_lobe, material_class == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_SMOOTH_TRANSMISSIVE);
#else
	sample.target_function_bsdf_approximation_flags = static_cast<unsigned char>(RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG);
#endif // #if BSDFKernelModel == BSDF_PRINCIPLED
}

/**
 * Final flag byte of a sample (0 = not in an analytic class) from the material part written by
 *ReSTIR_PT_target_function_bsdf_approximation_fill_rc_vertex().
 *
 * For any pixel that passes the zero tests of the target function and sees the reconnection vertex from above its shading normal, the target function is
 * then non-zero as soon as the pixel BSDF is:
 *	- the radiance has no negative channel and a positive luminance (a product of strictly positive colors with it has a positive luminance)
 *	- DI sample: no BSDF at the reconnection vertex in the target function, only the class bit
 *	- otherwise not an envmap path, no transmission lobe at the visible point (the volume state of the reconnection vertex BSDF evaluation would then
 *	  depend on the refraction at the pixel), the stored incident light direction is above the shading normal of the reconnection vertex with a cosine
 *	  above RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD and the reconnection vertex material is in an analytic class
 */
HIPRT_DEVICE unsigned char ReSTIR_PT_target_function_bsdf_approximation_sample_flags(const ReSTIRPTReservoirSample& sample)
{
	ColorRGB32F radiance = sample.rc_vertex_incident_radiance;
	if (radiance.r < 0.0f || radiance.g < 0.0f || radiance.b < 0.0f || radiance.luminance() <= 0.0f)
		return 0;

	if (sample.di_sample)
		// No BSDF at the reconnection vertex in the target function
		return static_cast<unsigned char>(RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG);

	if (sample.is_envmap_path() || bsdf_incident_light_info_transmission_lobe(sample.incident_light_info_at_visible_point))
		return 0;

	float3_t rc_vertex_shading_normal = sample.rc_vertex_shading_normal.unpack();
	if (hippt::dot(sample.rc_vertex_incident_light_direction, rc_vertex_shading_normal) <= RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD)
		return 0;

	return sample.target_function_bsdf_approximation_flags;
}

/**
 * Pixel-side value of the principled approximation from the lobe record of the pixel (one 8-byte load), view direction from the camera position
 *
 * Forced inline, as the other functions of the cheap path below: out of line, the sample and the vectors passed by reference live in scratch memory in
 * the caller, every field read here is a scratch load and the caller saves its callee-saved registers around the call
 */
HIPRT_DEVICE HIPRT_FORCEINLINE float ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value(const HIPRTRenderData& render_data,
																								   int pixel_index,
																								   const float3_t& shading_point,
																								   const float3_t& shading_normal,
																								   const float3_t& incident_light_direction,
																								   float cosine_term,
																								   bool domain_pixel)
{
#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
	float3_t view_direction = hippt::normalize(render_data.g_buffer.get_view_origin(render_data.current_camera.position, pixel_index) - shading_point);
#else
	float3_t view_direction = hippt::normalize(render_data.current_camera.position - shading_point);
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
	float view_cosine = hippt::dot(shading_normal, view_direction);

	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe =
		ReSTIR_PT_target_function_bsdf_approximation_decode_pixel_lobe(render_data.g_buffer.target_function_bsdf_approximation_lobe_records[pixel_index]);

	return ReSTIR_PT_target_function_bsdf_approximation_lobe_value(render_data, lobe, shading_normal, view_direction, incident_light_direction, view_cosine,
																   cosine_term, false, domain_pixel);
}

/**
 * Reconnection-side value of the principled approximation from the lobe stored in the sample, view direction from the reconnection vertex to the pixel at
 * 'shading_point'. 1 for a DI sample. No material fetch
 */
HIPRT_DEVICE HIPRT_FORCEINLINE float ReSTIR_PT_target_function_bsdf_approximation_rc_side_value(const HIPRTRenderData& render_data,
																								const ReSTIRPTReservoirSample& sample,
																								const float3_t& shading_point,
																								bool domain_pixel)
{
	if (sample.di_sample)
		return 1.0f;

	float3_t rc_vertex_shading_normal = sample.rc_vertex_shading_normal.unpack();
	float3_t view_direction			  = hippt::normalize(shading_point - sample.rc_vertex);
	float view_cosine				  = hippt::dot(view_direction, rc_vertex_shading_normal);
	float light_cosine				  = hippt::dot(sample.rc_vertex_incident_light_direction, rc_vertex_shading_normal);

	ReSTIRPTTargetFunctionBSDFApproximationLobe lobe = ReSTIR_PT_target_function_bsdf_approximation_decode_sample_lobe(sample);

	return ReSTIR_PT_target_function_bsdf_approximation_lobe_value(render_data, lobe, rc_vertex_shading_normal, view_direction,
																   sample.rc_vertex_incident_light_direction, view_cosine, light_cosine, true, domain_pixel);
}

/**
 * Whether the reconnection vertex of the sample (not a DI sample, class bit set) is in the smooth transmissive class: its BSDF can refract toward a pixel
 * below its shading normal (see ReSTIR_PT_target_function_bsdf_approximation_smooth_transmissive_class())
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_target_function_bsdf_approximation_sample_smooth_transmissive(const ReSTIRPTReservoirSample& sample)
{
	return sample.target_function_bsdf_approximation_lobe_alpha == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_TRANSMISSIVE_ALPHA_CODE &&
		   (sample.target_function_bsdf_approximation_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG) != 0;
}

/**
 * True when a perfectly smooth lobe of the pair can return its delta value: the pixel's lobe (pixel smooth bit, incident light info at the visible point,
 * view direction of the pixel, direction to the reconnection vertex) or the reconnection vertex lobe (sample smooth bit, incident light info at the sample
 * point, direction to the pixel, stored outgoing direction)
 *
 * With the delta replay shift, 'pixel_index' is the G-buffer pixel of 'shading_point' (RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_PARAMETER)
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_target_function_bsdf_approximation_pair_delta_peak_possible(const HIPRTRenderData& render_data,
																										  const ReSTIRPTReservoirSample& sample,
																										  unsigned int pixel_flags,
																										  const float3_t& shading_point,
																										  const float3_t& shading_normal,
																										  const float3_t& incident_light_direction
																											  RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_PARAMETER)
{
	if ((pixel_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG) != 0)
	{
#if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
		float3_t view_direction = hippt::normalize(render_data.g_buffer.get_view_origin(render_data.current_camera.position, pixel_index) - shading_point);
#else
		float3_t view_direction = hippt::normalize(render_data.current_camera.position - shading_point);
#endif // #if ReSTIR_PT_DeltaReplayShift == KERNEL_OPTION_TRUE
		if (ReSTIR_PT_target_function_bsdf_approximation_delta_peak_possible(sample.incident_light_info_at_visible_point, view_direction, shading_normal,
																			 incident_light_direction))
			return true;
	}

	if (!sample.di_sample && (sample.target_function_bsdf_approximation_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG) != 0)
	{
		float3_t rc_vertex_view_direction = hippt::normalize(shading_point - sample.rc_vertex);
		if (ReSTIR_PT_target_function_bsdf_approximation_delta_peak_possible(sample.incident_light_info_at_sample_point, rc_vertex_view_direction,
																			 sample.rc_vertex_shading_normal.unpack(),
																			 sample.rc_vertex_incident_light_direction))
			return true;
	}

	return false;
}

/**
 * True when the sample took the perfectly smooth analytic lobe of the pixel that produced it, at the visible point of that pixel: a delta trigger label
 * (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS) at the visible point and the smooth lobe flag in 'sample_pixel_flags', the flags of
 * the pixel that produced the sample (the input reservoirs of the union domain reuse are the initial candidates of their own pixel). Such a lobe is
 * sampled exactly along its mirror direction, so a pixel of the domain cannot produce the sample off its peak, and on its peak the pair takes the
 * fallback, which is zero there: the terms of the sample at the pixels of the domain are zero. The kernels skip them: no canonical probe, a zero own
 * term for the sample of a neighbor.
 *
 * The canonical sample is then the only producer of its delta-peak paths and its MIS weight must be 1 on them. A positive term at the pixels of the domain
 * (the analytic lobe off the peak) would keep a share c_c p_c / (c_c p_c + C / g x sum of p_j) of that contribution, which only holds when the own term
 * p_c carries the delta value of the BSDF: the stand-in of the cheap center fallback does not
 *
 * The flags are those of the pixel that produced the sample, not those of the pixel of the domain where a term is evaluated. A rough lobe labels its
 * samples with the same trigger infos as a perfectly smooth one, so at a perfectly smooth pixel of the domain the trigger label of a sample of a rough lobe
 * says nothing about the path, which is on no delta peak. A term zeroed there would depend on the pixel that produced the path and not on the path: the
 * probes of a path at that pixel would be zero while the own terms of the samples that the pixel itself produces along that path (with another label)
 * are positive, and the MIS weights would sum above 1
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_target_function_bsdf_approximation_visible_point_delta_lobe(const ReSTIRPTReservoirSample& sample,
																										  unsigned int sample_pixel_flags)
{
	return (sample_pixel_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG) != 0 &&
		   (sample.incident_light_info_at_visible_point & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS) != 0;
}

/**
 * True when the sample took a perfectly smooth lobe at its reconnection vertex, which a pixel of the reuse domain only produces on its delta peak: a delta
 * trigger label (RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS) at a reconnection vertex whose analytic lobe is perfectly smooth (the
 * smooth bit of the sample). Such a lobe is sampled exactly along its mirror direction, so a pixel of the domain cannot produce the sample off its peak,
 * and on its peak the pair takes the fallback, which is zero there: the term of that pixel is zero. The label and the smooth bit both belong to the
 * reconnection vertex of the sample: the same function of the path at every pixel. The visible point is tested by the kernels, which know the pixel that
 * produced the sample (ReSTIR_PT_target_function_bsdf_approximation_visible_point_delta_lobe())
 */
HIPRT_DEVICE HIPRT_FORCEINLINE bool ReSTIR_PT_target_function_bsdf_approximation_domain_pixel_delta_lobe(const ReSTIRPTReservoirSample& sample)
{
	return !sample.di_sample && (sample.target_function_bsdf_approximation_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_SMOOTH_LOBE_FLAG) != 0 &&
		   (sample.incident_light_info_at_sample_point & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_DELTA_TRIGGER_INFOS) != 0;
}

/**
 * Cheap path or fallback for a sample at a pixel whose flags are 'pixel_flags', for a pair that passed the zero tests of the target function (degenerate
 * distance, backfacing light of a DI sample, cosine <= 0 outside of a transmission lobe). The same decision in the probes and in the own terms.
 *
 * Returns RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_FALLBACK, RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CHEAP_PATH or
 * RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO (cheap path, the pixel is below the shading normal of the reconnection vertex: every lobe of the
 * reconnection vertex BSDF is zero)
 *
 * Forced inline for the reason given above ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value()
 *
 * With the delta replay shift, 'pixel_index' is the G-buffer pixel of 'shading_point' (RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_PARAMETER)
 */
HIPRT_DEVICE HIPRT_FORCEINLINE int ReSTIR_PT_target_function_bsdf_approximation_decision(const HIPRTRenderData& render_data,
																						 const ReSTIRPTReservoirSample& sample,
																						 unsigned int pixel_flags,
																						 const float3_t& shading_point,
																						 const float3_t& shading_normal,
																						 const float3_t& incident_light_direction,
																						 float cosine_term RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_PARAMETER)
{
	bool analytic_pixel = (pixel_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG) != 0;

	if (!analytic_pixel || sample.target_function_bsdf_approximation_flags == 0 || cosine_term <= RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD)
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_FALLBACK;

	if (!sample.di_sample)
	{
		// Side test of the reconnection vertex BSDF: the same view direction as in ReSTIR_PT_evaluate_target_function_bsdf(). Between 0 and the cosine
		// threshold, the fallback decides. Below the shading normal, every lobe of an opaque reconnection vertex is zero but a smooth transmissive one can
		// refract: the fallback decides
		float3_t rc_vertex_view_direction = hippt::normalize(shading_point - sample.rc_vertex);

		float rc_vertex_view_cosine = hippt::dot(rc_vertex_view_direction, sample.rc_vertex_shading_normal.unpack());
		if (rc_vertex_view_cosine <= 0.0f && !ReSTIR_PT_target_function_bsdf_approximation_sample_smooth_transmissive(sample))
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_ZERO;

		if (rc_vertex_view_cosine <= RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD)
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_FALLBACK;
	}

#if BSDFKernelModel != BSDF_LAMBERTIAN
	// A perfectly smooth lobe that can return its delta value for this pair goes to the fallback
	if (ReSTIR_PT_target_function_bsdf_approximation_pair_delta_peak_possible(
			render_data, sample, pixel_flags, shading_point, shading_normal, incident_light_direction RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_ARGUMENT(pixel_index)))
		return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_FALLBACK;
#endif // #if BSDFKernelModel != BSDF_LAMBERTIAN

	return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CHEAP_PATH;
}

/**
 * Approximation value of a pair (sample, pixel) on the cheap path (ReSTIR_PT_target_function_bsdf_approximation_decision() returned
 * RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CHEAP_PATH). 'domain_pixel': the pixel is a pixel of the reuse domain other than the center pixel (see
 * ReSTIR_PT_target_function_bsdf_approximation_lobe_value())
 *
 * Forced inline for the reason given above ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value()
 */
HIPRT_DEVICE HIPRT_FORCEINLINE float ReSTIR_PT_target_function_bsdf_approximation_cheap_path_value(const HIPRTRenderData& render_data,
																								   const ReSTIRPTReservoirSample& sample,
																								   int pixel_index,
																								   const float3_t& shading_point,
																								   const float3_t& shading_normal,
																								   const float3_t& incident_light_direction,
																								   float cosine_term,
																								   bool domain_pixel)
{
#if BSDFKernelModel == BSDF_LAMBERTIAN
	return cosine_term;
#else
	float pixel_side_value = ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value(render_data, pixel_index, shading_point, shading_normal,
																						   incident_light_direction, cosine_term, domain_pixel);

	return pixel_side_value * ReSTIR_PT_target_function_bsdf_approximation_rc_side_value(render_data, sample, shading_point, domain_pixel);
#endif // #if BSDFKernelModel == BSDF_LAMBERTIAN
}

/**
 * Approximation value of a pair (sample, pixel) on the fallback, from the full target function 'full_target_function' of the pair: the cosine at the pixel on
 * the support of the full target function (Lambertian BSDF), the full target function without the radiance of the sample otherwise (floored on its
 * support)
 *
 * Forced inline for the reason given above ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value()
 */
HIPRT_DEVICE HIPRT_FORCEINLINE float ReSTIR_PT_target_function_bsdf_approximation_fallback_value(const ReSTIRPTReservoirSample& sample,
																								 float full_target_function,
																								 float cosine_term)
{
	if (full_target_function <= 0.0f)
		return 0.0f;

#if BSDFKernelModel == BSDF_LAMBERTIAN
	return hippt::abs(cosine_term);
#else
	return hippt::max(full_target_function / hippt::max(sample.rc_vertex_incident_radiance.luminance(), 1.0e-30f),
					  RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR);
#endif // #if BSDFKernelModel == BSDF_LAMBERTIAN
}

#if ReSTIR_PT_UnionDomainCheapCenterFallback == KERNEL_OPTION_TRUE
/**
 * Stand-in for the fallback value of a pair (sample, pixel) at the center pixel (ReSTIR_PT_UnionDomainCheapCenterFallback), for a pair that passed the
 * zero tests of the target function: no material fetch, no BSDF evaluation and no random number. The center pixel terms only have to be > 0 wherever
 * the integrand of the center pixel is (see the top of this file): the stand-in is > 0 for every such pair, it only follows the full target function
 * less closely than the fallback value.
 *
 * Principled BSDF: the product of a pixel-side and a reconnection-side value, in the units of the cheap path:
 *	- a side with an analytic lobe (class bit of the pixel flags, non-zero sample flags) takes it (off the delta peak of a perfectly smooth lobe), with
 *	  its cosines clamped to RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD
 *	- a side without an analytic lobe, or whose light direction is below its shading normal (refraction), takes the cosine of the light direction
 *	  over pi, clamped to the same threshold
 *	- a DI sample or an envmap path has no reconnection side: 1
 * floored at RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR.
 *
 * Lambertian BSDF: the cosine at the pixel, floored, as the fallback value on the support of the full target function.
 *
 * 'pixel_flags' are the pixel flags of the pixel 'pixel_index' (padding byte of its packed shading normal). With the delta replay shift, 'pixel_index' is
 * the G-buffer pixel of 'shading_point'
 *
 * Forced inline for the reason given above ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value()
 */
HIPRT_DEVICE HIPRT_FORCEINLINE float ReSTIR_PT_target_function_bsdf_approximation_center_fallback_stand_in(const HIPRTRenderData& render_data,
																										   const ReSTIRPTReservoirSample& sample,
																										   unsigned int pixel_flags,
																										   int pixel_index,
																										   const float3_t& shading_point,
																										   const float3_t& shading_normal,
																										   const float3_t& incident_light_direction,
																										   float cosine_term)
{
#if BSDFKernelModel == BSDF_LAMBERTIAN
	return hippt::max(hippt::abs(cosine_term), RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_FLOOR);
#else
	float clamped_cosine_term = hippt::max(hippt::abs(cosine_term), RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD);

	// The class bit of the pixel flags is only set when the view direction of the pixel is above its shading normal with a cosine above the threshold
	float pixel_side_value = clamped_cosine_term * hippt::M_INV_PI;
	if ((pixel_flags & RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CLASS_FLAG) != 0 && cosine_term > 0.0f)
		pixel_side_value = ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value(render_data, pixel_index, shading_point, shading_normal,
																						 incident_light_direction, clamped_cosine_term, false);

	float rc_side_value = 1.0f;
	if (!sample.di_sample && !sample.is_envmap_path())
	{
		float3_t rc_vertex_shading_normal = sample.rc_vertex_shading_normal.unpack();
		float3_t rc_vertex_view_direction = hippt::normalize(shading_point - sample.rc_vertex);

		float rc_vertex_view_cosine	 = hippt::dot(rc_vertex_view_direction, rc_vertex_shading_normal);
		float rc_vertex_light_cosine = hippt::dot(sample.rc_vertex_incident_light_direction, rc_vertex_shading_normal);

		float clamped_rc_vertex_light_cosine = hippt::max(hippt::abs(rc_vertex_light_cosine), RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD);

		// The lobe stored in the sample is complete only with non-zero sample flags, which hold its Fresnel code: the reconnection vertex material is then
		// in an analytic class and the other conditions of ReSTIR_PT_target_function_bsdf_approximation_sample_flags() hold
		bool analytic_rc_vertex = sample.target_function_bsdf_approximation_flags != 0;

		rc_side_value = clamped_rc_vertex_light_cosine * hippt::M_INV_PI;
		if (analytic_rc_vertex && rc_vertex_view_cosine > 0.0f && rc_vertex_light_cosine > 0.0f)
		{
			ReSTIRPTTargetFunctionBSDFApproximationLobe rc_vertex_lobe = ReSTIR_PT_target_function_bsdf_approximation_decode_sample_lobe(sample);

			rc_side_value = ReSTIR_PT_target_function_bsdf_approximation_lobe_value(
				render_data, rc_vertex_lobe, rc_vertex_shading_normal, rc_vertex_view_direction, sample.rc_vertex_incident_light_direction,
				hippt::max(rc_vertex_view_cosine, RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_THRESHOLD), clamped_rc_vertex_light_cosine, true, false);
		}
	}

	return hippt::max(pixel_side_value * rc_side_value, RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR);
#endif // #if BSDFKernelModel == BSDF_LAMBERTIAN
}
#endif // #if ReSTIR_PT_UnionDomainCheapCenterFallback == KERNEL_OPTION_TRUE

/**
 * Approximation of an own term of the MIS weights at the center pixel: the sample 'sample' at the G-buffer pixel 'pixel_index' (the canonical sample at
 * the center pixel), whose full target function 'own_full_target_function' is known (no visibility test: the sample is visible from that pixel). The same
 * function of (sample, pixel) as ReSTIR_PT_evaluate_target_function_at_pixel() without 'atNeighborPixel', with no BSDF evaluation: the fallback value
 * comes from the known full target function. Not for a pixel of the reuse domain other than the center pixel: its fallback is zero there (see the top of
 * this file), the own term of a neighbor's sample at its pixel is ReSTIR_PT_evaluate_target_function_at_pixel() with 'atNeighborPixel'.
 *
 * A known full target function can be > 0 where a re-evaluation at the current G-buffer is 0 (a stored delta-peak target of a perfectly smooth lobe whose
 * mirror direction moved). The support of the own term must be the one of 'own_full_target_function': a zero cheap value then takes the fallback value
 *
 * 'center_fallback_stand_in' is set to true when the own term is the stand-in of the cheap center fallback
 * (ReSTIR_PT_target_function_bsdf_approximation_center_fallback_stand_in()), false otherwise. The resampling target function of the sample then comes
 * from 'own_full_target_function' instead (see spmis_union_domain_shadow_split_canonical_resampling_target_function())
 *
 * Forced inline for the reason given above ReSTIR_PT_target_function_bsdf_approximation_pixel_side_value()
 */
HIPRT_DEVICE HIPRT_FORCEINLINE float ReSTIR_PT_target_function_bsdf_approximation_own_term(
	const HIPRTRenderData& render_data, const ReSTIRPTReservoirSample& sample, int pixel_index, float own_full_target_function, bool& center_fallback_stand_in)
{
	center_fallback_stand_in = false;

	if (own_full_target_function <= 0.0f)
		return 0.0f;

#if BSDFKernelModel == BSDF_LAMBERTIAN
	// Probes: the cosine at the pixel on the cheap path or on the support of the full target function. On the support of 'own_full_target_function', that
	// is the cosine whatever the decision, floored so that it never rounds to 0
	float3_t shading_point = render_data.g_buffer.primary_hit_position[pixel_index];

	float3_t incident_light_direction;
	if (sample.is_envmap_path())
		incident_light_direction = sample.rc_vertex;
	else
	{
		incident_light_direction = sample.rc_vertex - shading_point;

		float distance_to_sample_point = hippt::length(incident_light_direction);
		if (distance_to_sample_point <= 1.0e-6f)
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_FLOOR;

		incident_light_direction /= distance_to_sample_point;
	}

	float cosine = hippt::abs(hippt::dot(incident_light_direction, render_data.g_buffer.shading_normals[pixel_index].unpack()));

	return hippt::max(cosine, RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_COSINE_FLOOR);
#else
	float3_t shading_point								 = render_data.g_buffer.primary_hit_position[pixel_index];
	Octahedral24BitNormalPadded32b packed_shading_normal = render_data.g_buffer.shading_normals[pixel_index];
	float3_t shading_normal								 = packed_shading_normal.unpack();

	float3_t incident_light_direction;
	if (sample.is_envmap_path())
		incident_light_direction = sample.rc_vertex;
	else
	{
		incident_light_direction = sample.rc_vertex - shading_point;

		float distance_to_sample_point = hippt::length(incident_light_direction);
		if (distance_to_sample_point <= 1.0e-6f)
			return RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_VALUE_FLOOR;

		incident_light_direction /= distance_to_sample_point;
	}

	float cosine_term = hippt::dot(incident_light_direction, shading_normal);

	int decision =
		ReSTIR_PT_target_function_bsdf_approximation_decision(render_data, sample, packed_shading_normal.get_padding(), shading_point, shading_normal,
															  incident_light_direction, cosine_term RESTIR_PT_DELTA_REPLAY_PIXEL_INDEX_ARGUMENT(pixel_index));

	float own_term_value = 0.0f;
	if (decision == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_CHEAP_PATH)
		own_term_value = ReSTIR_PT_target_function_bsdf_approximation_cheap_path_value(render_data, sample, pixel_index, shading_point, shading_normal,
																					   incident_light_direction, cosine_term, false);

	if (decision == RESTIR_PT_TARGET_FUNCTION_BSDF_APPROXIMATION_FALLBACK || !(own_term_value > 0.0f))
	{
		// The fallback, or a zero cheap value with a known full target function > 0
#if ReSTIR_PT_UnionDomainCheapCenterFallback == KERNEL_OPTION_TRUE
		// The same function of (sample, pixel) as the neighbors' samples at the center pixel, whose fallback is this stand-in
		own_term_value = ReSTIR_PT_target_function_bsdf_approximation_center_fallback_stand_in(
			render_data, sample, packed_shading_normal.get_padding(), pixel_index, shading_point, shading_normal, incident_light_direction, cosine_term);
		center_fallback_stand_in = true;
#else
		own_term_value = ReSTIR_PT_target_function_bsdf_approximation_fallback_value(sample, own_full_target_function, cosine_term);
#endif // #if ReSTIR_PT_UnionDomainCheapCenterFallback == KERNEL_OPTION_TRUE
	}

#if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE
	// Glossy replay shift: the rough lobe class integrand at a glossy pixel (GlossyReplayPosterior.h), the same factor as the probes
	own_term_value *= ReSTIR_PT_glossy_replay_approximation_rough_factor(render_data, sample, pixel_index, packed_shading_normal.get_padding(), shading_point,
																		 shading_normal, incident_light_direction);
#endif // #if ReSTIR_PT_GlossyReplayShift == KERNEL_OPTION_TRUE

	return own_term_value;
#endif // #if BSDFKernelModel == BSDF_LAMBERTIAN
}

/**
 * Resampling target function of the union domain reuse: the approximation 'approximation_value' of the sample at a pixel
 * (ReSTIR_PT_evaluate_target_function_at_pixel() with the approximation, or an own term) times the luminance of the radiance of the sample.
 *
 * Principled BSDF: on the fallback, the approximation is the full target function divided by that luminance (floored), this is the full target function.
 * On the cheap path, the analytic lobes times that luminance. Lambertian BSDF: the cosine at the pixel times that luminance. With the cheap center fallback
 * (ReSTIR_PT_UnionDomainCheapCenterFallback), the stand-in of the center pixel times that luminance on the fallback, except for the canonical sample whose
 * resampling target function is then its full target function (spmis_union_domain_shadow_split_canonical_resampling_target_function()).
 *
 * > 0 wherever the target function is (zero exactly where it is without the cheap center fallback), which keeps the resampling unbiased: the UCW of the
 * output sample is computed with the same function as its resampling weight and the shading pass evaluates the full integrand. The output reservoir stores this
 * function, which no later pass reads as a target function: the union domain reuse only runs without temporal reuse and with a single spatial reuse pass
 * (ReSTIRPTSettings::do_spmis_union_domain_reuse())
 */
HIPRT_DEVICE float ReSTIR_PT_resampling_target_function_bsdf_approximation(const ReSTIRPTReservoirSample& sample, float approximation_value)
{
	return approximation_value * hippt::max(sample.rc_vertex_incident_radiance.luminance(), 1.0e-30f);
}

#endif // #ifndef DEVICE_RESTIR_PT_SPATIAL_TARGET_FUNCTION_BSDF_APPROXIMATION_H

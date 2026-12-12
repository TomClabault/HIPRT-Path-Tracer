/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_RESTIR_SPMIS_BUILD_NEIGHBOR_RECORDS_H
#define KERNELS_RESTIR_SPMIS_BUILD_NEIGHBOR_RECORDS_H

#include "Device/includes/BSDFs/BSDFDispatcher.h"
#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Hash.h"
#include "Device/includes/Material.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"
#include "Device/includes/ReSTIR/PT/SpatialSPMISUnionDomain.h"

#include "HostDeviceCommon/RenderData.h"

/**
 * Neighbor records of the SPMIS union domain reuse (ReSTIRPTSPMISUnionDomainSettings::neighbor_records, layout documented above
 * spmis_neighbor_record_write_normal() in SpatialSPMISUnionDomain.h).
 *
 * One thread per pixel: every pixel with a non-zero spatial reuse input reservoir writes its record at its slot in its SPMIS cell (cell_offsets[cell] +
 * index_in_cell, the same slot as in pixel_indices_sorted). The records let the neighbor selection of every center pixel evaluate the visibility-free
 * shifted integrand of all the non-zero neighbors of its domain in a few FLOPs (spmis_neighbor_record_target()).
 *
 * Must run after the cells of the frame are counted (cell confidence sums, index in cell) and their offsets computed
 */
#ifdef __KERNELCC__
// HIP does not support dynamic initialization of device pointers in constant memory, so keep the uploaded structure as raw bytes.
extern "C"
{
	HIPRT_DEVICE __constant__ unsigned char RESTIR_PT_SPMIS_RENDER_DATA[sizeof(HIPRTRenderData)];
}
// The kernel does not declare the 64 threads of its blocks with __launch_bounds__(64): declared, they let the compiler use more than the 192 VGPRs
// of a 1024-thread block, and the kernel then runs at fewer than the 8 waves per SIMD of 192 VGPRs, with which it is faster
GLOBAL_KERNEL_SIGNATURE(void) ReSTIR_PT_SPMIS_BuildNeighborRecords()
#else  // #ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) inline ReSTIR_PT_SPMIS_BuildNeighborRecords(HIPRTRenderData render_data, unsigned int pixel_index)
#endif // #ifdef __KERNELCC__
{
#ifdef __KERNELCC__
	HIPRTRenderData& render_data = *reinterpret_cast<HIPRTRenderData*>(RESTIR_PT_SPMIS_RENDER_DATA);

	unsigned int pixel_index = blockIdx.x * blockDim.x + threadIdx.x;
#endif

	unsigned int pixel_count = render_data.render_settings.render_resolution.x * render_data.render_settings.render_resolution.y;
	if (pixel_index >= pixel_count)
		return;

	const ReSTIRPTSPMISSettings& spmis_settings = render_data.render_settings.restir_pt_settings.spmis_settings;

	unsigned int cell_index = spmis_settings.all_pixel_hashes[pixel_index];
	if (cell_index == HashGrid::UNDEFINED_CHECKSUM_OR_GRID_INDEX)
		// No cell, the pixel is never a neighbor
		return;

	const ReSTIRPTReservoir& reservoir = render_data.render_settings.restir_pt_settings.spatial_pass.input_reservoirs[pixel_index];
	if (reservoir.UCW <= 0.0f)
		// Only the non-zero reservoirs are selected as neighbors and have a record
		return;

	float3_t rc_vertex_normal = reservoir.sample.rc_vertex_geometric_normal.unpack();
	float3_t shading_point	  = render_data.g_buffer.primary_hit_position[pixel_index];

	// Radiance leaving the reconnection vertex toward the shading point of this pixel and inverse of the solid angle to area conversion of this pixel
	float outgoing_radiance_luminance;
	float inverse_area_to_solid_angle = 1.0f;

	// Lobe ratio of the reconnection vertex (spmis_neighbor_record_lobe_ratio() in SpatialSPMISUnionDomain.h): Lambertian unless the sample has an
	// analytic glossy lobe there
	unsigned int lobe_ratio_codes = RESTIR_PT_SPMIS_NEIGHBOR_RECORD_LOBE_RATIO_NO_SPECULAR_CODES;
	unsigned int lobe_alpha_code  = 0;

	if (reservoir.sample.is_envmap_path())
		outgoing_radiance_luminance = reservoir.sample.rc_vertex_incident_radiance.luminance();
	else
	{
		float3_t to_shading_point	= shading_point - reservoir.sample.rc_vertex;
		float distance_2			= hippt::dot(to_shading_point, to_shading_point);
		float cosine_at_rc_vertex	= hippt::abs(hippt::dot(rc_vertex_normal, to_shading_point)) / hippt::sqrt(distance_2);
		inverse_area_to_solid_angle = cosine_at_rc_vertex > 0.0f ? distance_2 / cosine_at_rc_vertex : 0.0f;

		if (reservoir.sample.di_sample)
			outgoing_radiance_luminance = reservoir.sample.rc_vertex_incident_radiance.luminance();
		else
		{
			// BSDF * cosine at the reconnection vertex toward the shading point of this pixel. Exact for any center pixel that the sample is shifted to if
			// the material of the reconnection vertex is Lambertian (the throughput then does not depend on the outgoing direction)
			Xorshift32Generator random_number_generator(wang_hash(pixel_index + 1u));

			int rc_vertex_material_index							= render_data.buffers.material_indices[reservoir.sample.rc_vertex_primitive_index];
			DeviceUnpackedPrincipledFullMaterial rc_vertex_material = get_intersection_material(
				render_data, rc_vertex_material_index, make_float2(reservoir.sample.rc_vertex_texcoords_u, reservoir.sample.rc_vertex_texcoords_v));

			RayVolumeState ray_volume_state;
			BSDFIncidentLightInfo incident_light_info_at_sample_point = reservoir.sample.incident_light_info_at_sample_point;
			float3_t view_direction									  = hippt::normalize(to_shading_point);
			float3_t rc_vertex_shading_normal						  = reservoir.sample.rc_vertex_shading_normal.unpack();
			BSDFContext rc_vertex_context(view_direction, rc_vertex_shading_normal, rc_vertex_normal, reservoir.sample.rc_vertex_incident_light_direction,
										  incident_light_info_at_sample_point, ray_volume_state, false, rc_vertex_material, 0.0f);

			float bsdf_pdf;
			ColorRGB32F rc_vertex_throughput = bsdf_dispatcher_eval(render_data, rc_vertex_context, bsdf_pdf, random_number_generator) *
											   hippt::abs(hippt::dot(reservoir.sample.rc_vertex_incident_light_direction, rc_vertex_shading_normal));
			outgoing_radiance_luminance = (rc_vertex_throughput * reservoir.sample.rc_vertex_incident_radiance).luminance();

			// A perfectly smooth lobe at the reconnection vertex is evaluated above in the sample's own configuration, where it takes the engine's
			// delta value, but it is zero toward the shading point of any other pixel: the sample has no shifted contribution anywhere. Its selection
			// target is zero so that the neighbor selection does not spend its picks on it, which would leave the center pixel with only its own sample
			bool smooth_reflection_sampled = is_perfectly_smooth_reflection_sampled(rc_vertex_material, incident_light_info_at_sample_point);
			bool smooth_refraction_sampled = incident_light_info_at_sample_point == BSDFIncidentLightInfo::LIGHT_DIRECTION_SAMPLED_FROM_GLASS_REFRACT_LOBE &&
											 MaterialUtils::is_perfectly_smooth(rc_vertex_material.roughness);
			if (smooth_reflection_sampled || smooth_refraction_sampled)
				outgoing_radiance_luminance = 0.0f;

			lobe_ratio_codes = spmis_neighbor_record_encode_lobe_ratio(render_data, reservoir.sample, view_direction, rc_vertex_normal, lobe_alpha_code);
		}
	}

	// The neighbor selection scales this confidence sum to the one of the whole domain. No non-canonical confidence scaling: the union domain reuse
	// doesn't use it
	float cell_confidence_sum = static_cast<float>(spmis_settings.cell_confidence_sums[cell_index]);
	float qk				  = outgoing_radiance_luminance * inverse_area_to_solid_angle;

	unsigned int record_slot = spmis_settings.cell_offsets[cell_index] + spmis_settings.all_pixels_index_in_cell[pixel_index];
	float* record			 = spmis_settings.union_domain.neighbor_records + record_slot * RESTIR_PT_SPMIS_UNION_DOMAIN_NEIGHBOR_RECORD_FLOAT_COUNT;

	// Every field of the reservoir that the record needs is read before the first store to the record: a store through the record pointer may
	// alias the reservoir, whose fields read after it would be loaded again
	float3_t record_rc_vertex = reservoir.sample.rc_vertex;
	// The padding byte of the packed normal marks an envmap path, which has no normal
	float record_normal = spmis_neighbor_record_write_normal(reservoir.sample.rc_vertex_geometric_normal, reservoir.sample.is_envmap_path());
	// Negative for DI samples, see the backfacing light test of spmis_neighbor_record_target()
	float record_signed_qk		 = !reservoir.sample.is_envmap_path() && reservoir.sample.di_sample ? -qk : qk;
	float record_target_function = reservoir.sample.target_function;
	// Incident light direction at the reconnection vertex with the alpha code of its specular lobe, for the lobe ratio
	Octahedral24BitNormalPadded32b packed_light_direction(reservoir.sample.rc_vertex_incident_light_direction);
	packed_light_direction.set_padding(static_cast<unsigned char>(lobe_alpha_code));

	float record_light_direction;
	memcpy(&record_light_direction, &packed_light_direction, sizeof(float));

	// Same importance as in the alias table of the cell (ReSTIR_PT_SPMIS_BuildAliasTables)
	float record_importance = reservoir.confidence * reservoir.UCW * record_target_function;

	// The record is written with two 16-byte stores: the two float4 that the neighbor selection reads it as
	float4_t* record_vectors = reinterpret_cast<float4_t*>(record);
	record_vectors[0]		 = make_float4(record_rc_vertex.x, record_rc_vertex.y, record_rc_vertex.z, record_normal);
	record_vectors[1]		 = make_float4(record_light_direction, spmis_neighbor_record_pack_qk(record_signed_qk, lobe_ratio_codes), record_importance,
										   cell_confidence_sum * record_target_function);
}

#endif // #ifndef KERNELS_RESTIR_SPMIS_BUILD_NEIGHBOR_RECORDS_H

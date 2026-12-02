/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef RESTIR_PT_DELTA_REPLAY_BUFFERS_H
#define RESTIR_PT_DELTA_REPLAY_BUFFERS_H

#include "Device/includes/GBufferDevice.h"
#include "Device/includes/ReSTIR/PT/Reservoir.h"
#include "HIPRT-Orochi/OrochiBuffer.h"
#include "HostDeviceCommon/ReSTIR/ReSTIRPTDeltaReplaySettings.h"
#include "Renderer/CPUGPUCommonDataStructures/ReSTIR/ReSTIRPTSPMISDataHost.h"

/**
 * Buffers of one level of the delta replay shift of ReSTIR PT (ReSTIRPTDeltaReplaySettings): its mirror G-buffer, delta factors, own hits, the input
 * and output reservoirs of its pass and the SPMIS cells of its pass
 */
struct ReSTIRPTDeltaReplayLevelBuffers
{
	void resize(unsigned int width, unsigned int height)
	{
		int pixel_count = static_cast<int>(width * height);

		materials.resize(pixel_count);
		first_hit_prim_indices.resize(pixel_count);
		positions.resize(pixel_count);
		shading_normals.resize(pixel_count);
		geometric_normals.resize(pixel_count);
		lobe_records.resize(pixel_count);
		view_origins.resize(pixel_count);
		delta_factors.resize(pixel_count);
		own_hits.resize(pixel_count);
		input_reservoirs.resize(pixel_count);
		output_reservoirs.resize(pixel_count);

		// No mirror point until the first mirror pass, no own hit until the first initial candidates
		first_hit_prim_indices.memset_whole_buffer(-1);
		ReSTIRPTDeltaReplayOwnHit empty_own_hit;
		own_hits.memset_whole_buffer(empty_own_hit);

		spmis_data.resize(width, height);
		spmis_data.resize_union_domain_buffers(width, height);
	}

	void free()
	{
		materials.free_no_error();
		first_hit_prim_indices.free_no_error();
		positions.free_no_error();
		shading_normals.free_no_error();
		geometric_normals.free_no_error();
		lobe_records.free_no_error();
		view_origins.free_no_error();
		delta_factors.free_no_error();
		own_hits.free_no_error();
		input_reservoirs.free_no_error();
		output_reservoirs.free_no_error();

		spmis_data.free();
	}

	GBufferDevice get_g_buffer_device()
	{
		GBufferDevice g_buffer;
		g_buffer.materials										 = materials.get_device_pointer();
		g_buffer.first_hit_prim_index							 = first_hit_prim_indices.get_device_pointer();
		g_buffer.primary_hit_position							 = positions.get_device_pointer();
		g_buffer.shading_normals								 = shading_normals.get_device_pointer();
		g_buffer.geometric_normals								 = geometric_normals.get_device_pointer();
		g_buffer.target_function_bsdf_approximation_lobe_records = lobe_records.get_device_pointer();
		g_buffer.view_origins									 = view_origins.get_device_pointer();

		return g_buffer;
	}

	std::size_t get_byte_size() const
	{
		return materials.get_byte_size() + first_hit_prim_indices.get_byte_size() + positions.get_byte_size() + shading_normals.get_byte_size() +
			   geometric_normals.get_byte_size() + lobe_records.get_byte_size() + view_origins.get_byte_size() + delta_factors.get_byte_size() +
			   own_hits.get_byte_size() + input_reservoirs.get_byte_size() + output_reservoirs.get_byte_size() + spmis_data.get_byte_size();
	}

	OrochiBuffer<DevicePackedEffectiveMaterial> materials;
	OrochiBuffer<int> first_hit_prim_indices;
	OrochiBuffer<float3_t> positions;
	OrochiBuffer<Octahedral24BitNormalPadded32b> shading_normals;
	OrochiBuffer<Octahedral24BitNormalPadded32b> geometric_normals;
	OrochiBuffer<ReSTIRPTTargetFunctionBSDFApproximationPixelLobeRecord> lobe_records;
	OrochiBuffer<float3_t> view_origins;
	OrochiBuffer<ColorRGB32F> delta_factors;
	OrochiBuffer<ReSTIRPTDeltaReplayOwnHit> own_hits;
	OrochiBuffer<ReSTIRPTReservoir> input_reservoirs;
	OrochiBuffer<ReSTIRPTReservoir> output_reservoirs;

	ReSTIRPTSPMISDataHost<OrochiBuffer> spmis_data;

	// The cell variance of the SPMIS cells of the level is computed at the first frame of the level's pass, as at the first frame of a render
	bool compute_cell_variance_next_frame = true;
};

#endif // #ifndef RESTIR_PT_DELTA_REPLAY_BUFFERS_H

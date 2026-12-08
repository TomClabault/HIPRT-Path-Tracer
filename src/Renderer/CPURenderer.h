/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef CPU_RENDERER_H
#define CPU_RENDERER_H

#include "HostDeviceCommon/RenderData.h"

#include "Image/EnvmapRGBE9995.h"
#include "Image/Image.h"
#include "Renderer/BVH.h"
#include "Renderer/CPUDataStructures/GBufferCPUData.h"
#include "Renderer/CPUDataStructures/GMoNCPUData.h"
#include "HostDeviceCommon/Material/MaterialPacked.h"
#include "Renderer/CPUDataStructures/NEEPlusPlusCPUData.h"
#include "Renderer/CPUGPUCommonDataStructures/BSDFDataHost.h"
#include "Renderer/CPUGPUCommonDataStructures/IlluminationAwareKDTreeDataHost.h"
#include "Renderer/CPUGPUCommonDataStructures/ReSTIR/PG/ReSTIRPGDistributionSoAHost.h"
#include "Renderer/CPUGPUCommonDataStructures/ReSTIR/PG/ReSTIRPGSplattingSampleSoAHost.h"
#include "Renderer/CPUGPUCommonDataStructures/ReSTIR/PG/ReSTIRPGSufficientStatisticsSoAHost.h"
#include "Renderer/CPUGPUCommonDataStructures/ReSTIR/ReSTIRPTSPMISDataHost.h"
#include "Renderer/CPUGPUCommonDataStructures/ReSTIR/ReSTIRPTWavefrontDataHost.h"
#include "Renderer/CPUGPUCommonDataStructures/WavefrontDataHost.h"
#include "Renderer/LightTree/LightTreeATSBuilder.h"
#include "Renderer/LightTree/LightTreeSGBuilder.h"
#include "Scene/SceneParser.h"

#include <functional>
#include <memory>
#include <vector>

class CPURenderer
{
public:
	CPURenderer(int width, int height);

	void setup_bsdfs_data();

	void setup_nee_plus_plus();
	void setup_gmon();
	void GMoN_post_sample_update();
	void ReSTIR_PT_post_sample_update();

	void set_scene(Scene& parsed_scene);
	void compute_emissives_power_alias_table(const Scene& scene);
	void set_envmap(Image32Bit& envmap_image);
	void set_camera(Camera& camera);

	void setup_buffers();
	void update_render_data();
	void bsdfs_data_to_device();

	HIPRTRenderData& get_render_data();
	HIPRTRenderSettings& get_render_settings();
	Image32Bit& get_framebuffer();

	void render();
	void pre_frame_render_update(int frame_number);
	void post_sample_update(int frame_number);
	void update_cameras(int sample);

	void reset();
	void illumination_aware_kd_tree_reset();
	void illumination_aware_kd_tree_post_sample_update();

	void debug_render_pass(std::function<void(int, int)> render_pass_function);

	void nee_plus_plus_cache_visibility_pass();
	void camera_rays_pass();
	void hierarchical_adaptive_sampling_pass();
	void ReSTIR_PT_pass();
	void ReSTIR_PG_pass();

	void tracing_pass();

	void configure_ReSTIR_PT_initial_candidates_pass();
	void configure_ReSTIR_PT_temporal_reuse_pass();
	void configure_ReSTIR_PT_spatial_reuse_pass();
	void configure_ReSTIR_PT_shading_pass(bool spatial_reuse_launched);

	void launch_ReSTIR_PT_initial_candidates_pass();
	/**
	 * Shades the paths of every material family queue at the bounce 'bounce_index' of the path tree 'path_tree_index' of the wavefront
	 * initial candidates
	 */
	void launch_ReSTIR_PT_wavefront_shade_pass(unsigned int bounce_index, unsigned int bounce_count, unsigned int path_tree_index);
	/**
	 * Copies the primary hits material family queues filled by the camera rays pass to the backup queues of the ReSTIR PT state if 'backup',
	 * from them otherwise
	 */
	void copy_ReSTIR_PT_primary_material_family_queues(bool backup);
	void reset_ReSTIR_PT_material_family_counts();
	void launch_ReSTIR_PT_spmis_create_reuse_cells_pass(ReSTIRPTReservoir* input_reservoirs);
	void launch_ReSTIR_PT_temporal_reuse_pass();
	/**
	 * Returns true if a spatial reuse pass ran and wrote ReSTIRPTSpatialPassSettings::output_reservoirs
	 */
	bool launch_ReSTIR_PT_spatial_reuse_pass();
	void launch_ReSTIR_PT_shading_pass();

	void ReSTIR_PG_reset_hash_grid();
	void ReSTIR_PG_reset_distributions();

	void gmon_compute_median_of_means();

	void tonemap(float gamma, float exposure);

private:
	int2_t m_resolution;

	Image32Bit m_framebuffer;
	std::vector<ColorRGB32F> m_last_frame_ray_colors;

	std::vector<unsigned int> m_updated_random_seeds;
	std::vector<unsigned int> m_input_random_seeds;

	std::vector<unsigned char> m_pixel_active_buffer;
	// Per pixel statistics of learning to cluster to choose between the envmap and the emissive lights at the primary hit
	std::vector<LearningToClusterPixelEnvmapStatistics> m_learning_to_cluster_pixel_envmap_statistics;
	std::vector<ColorRGB32F> m_denoiser_albedo;
	std::vector<float3_t> m_denoiser_normals;

	std::vector<int> m_pixel_sample_count;
	std::vector<int> m_pixel_converged_sample_count;
	std::vector<float> m_pixel_luminance;
	std::vector<float> m_pixel_squared_luminance;
	std::vector<float> m_hierarchical_adaptive_sampling_error;
	std::vector<float> m_hierarchical_adaptive_sampling_summed_area;
	std::vector<HierarchicalAdaptiveSamplingNode> m_hierarchical_adaptive_sampling_nodes;
	AtomicType<unsigned int> m_hierarchical_adaptive_sampling_node_count = 0;
	unsigned char m_still_one_ray_active								 = true;
	AtomicType<unsigned int> m_stop_noise_threshold_count;

	RGBE9995Envmap<false> m_packed_envmap;
	std::vector<float> m_envmap_cdf;
	std::vector<float> m_envmap_alias_table_probas;
	std::vector<int> m_envmap_alias_table_alias;

	// Alias table for sampling emissive triangles in the scene proportional to
	// their power
	std::vector<float> m_power_alias_table_probas;
	std::vector<int> m_power_alias_table_alias;

	LightTreeATSBuilder m_light_tree_builder_ats;
	LightTreeATSBuildResult<std::vector> m_light_tree_ats_build_result;

	LightTreeSGBuilder m_light_tree_builder_sg;
	LightTreeSGBuildResult<std::vector> m_light_tree_sg_build_result;

	NEEPlusPlusCPUData m_nee_plus_plus;

	GMoNCPUData m_gmon;

	std::vector<DevicePackedTexturedMaterial> m_gpu_packed_materials;
	// Keeps track of which material is fully opaque or not
	std::vector<unsigned char> m_material_opaque;
	// See RenderBuffers::triangles_opaque_bitfield
	std::vector<unsigned int> m_triangles_opaque_bitfield;

	GBufferCPUData m_g_buffer;
	GBufferCPUData m_g_buffer_prev_frame;

	// Random number generator for given a random seed to the threads at each sample
	Xorshift32Generator m_rng;

	struct ReSTIRPTState
	{
		std::vector<ReSTIRPTReservoir> initial_candidates_reservoirs;
		// See ReSTIRPTInitialCandidatesPassSettings::initial_candidates_working_samples_buffer
		std::vector<ReSTIRPTReservoirSample> initial_candidates_working_samples;
		std::vector<ReSTIRPTReservoir> temporal_reservoirs;
		std::vector<ReSTIRPTReservoir> spatial_reservoirs;

		ReSTIRPTSPMISDataHost<std::vector> spmis_data;
		// Per-pixel state of the union domain spatial reuse kernels: every array of ReSTIRPTSPMISUnionDomainShadowSplitBuffers in one allocation
		std::vector<float4_t> spmis_union_domain_shadow_split_buffer;

		// Per-path state and queues of the wavefront initial candidates, one path per pixel
		WavefrontDataHost<std::vector> wavefront_data;
		ReSTIRPTWavefrontDataHost<std::vector> restir_pt_wavefront_data;
		// The tracing of the first path tree overwrites the material family queues of the primary hits with the families of the secondary hits.
		// The next path trees start from the same primary hits: the queues are kept in these buffers, only allocated with more than one path tree
		std::vector<unsigned int> primary_material_family_indices_backup;
		std::vector<unsigned int> primary_material_family_counts_backup;
	} m_restir_pt_state;

	struct ReSTIRPGState
	{
		ReSTIRPGSplattingSampleSoAHost<std::vector> splatting_samples_soa_buffer;

		ReSTIRPGDistributionSoAHost<std::vector> hash_grid_distributions_soa_buffer;
		std::vector<AtomicType<unsigned int>> hash_grid_checksums;
		std::vector<AtomicType<unsigned int>> grid_cell_alive;
		AtomicType<unsigned int> grid_cell_alive_count;
		std::vector<unsigned int> grid_cell_alive_list;

		// Buffers used during the splatting phase to accumulate sample data (expectation phase of the EM algorithm)
		ReSTIRPGSufficientStatisticsSoAHost<std::vector> hash_grid_distributions_sufficient_statistics_soa_buffer;
	} m_restir_pg_state;

	struct IlluminationAwareKDTreeState
	{
		IlluminationAwareKDTreeDataHost<std::vector> illumination_aware_kd_tree;

		bool lookahead_frontier_initialized		= false;
		bool current_frontier_uses_first_buffer = true;
		uint32_t next_creation_tag				= 0;
		int split_iterations_per_SPP			= 3;
		bool auto_split_iterations_per_SPP		= true;
		int lightcut_refinement_rounds_per_SPP	= 3;
	} m_illumination_aware_kd_tree_state;

	BSDFDataHost m_bsdf_data_cpu_data;

	std::vector<Triangle> m_triangle_buffer;
	std::vector<Triangle> m_emissive_triangles_buffer;
	std::shared_ptr<BVH> m_bvh;
	// The light BVH is only used for tracing rays. This is a BVH built only over the emissive
	// triangles of the scene.
	//
	// This is not a light hierarchy for light sampling
	std::shared_ptr<BVH> m_light_bvh;

	Camera m_camera;
	AABB m_scene_bounding_box;
	HIPRTRenderData m_render_data;
};

#endif // #ifndef CPU_RENDERER_H

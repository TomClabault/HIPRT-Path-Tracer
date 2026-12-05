/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef HIPRT_SCENE_H
#define HIPRT_SCENE_H

#include "HIPRT-Orochi/GPUMemoryTracker.h"
#include "HIPRT-Orochi/HIPRTOrochiUtils.h"
#include "HIPRT-Orochi/OrochiTexture.h"
#include "HIPRT-Orochi/OrochiBuffer.h"
#include "HostDeviceCommon/Material/MaterialPacked.h"
#include "UI/ImGui/ImGuiLogger.h"

#include "hiprt/hiprt.h"
#include "Orochi/Orochi.h"

#include <algorithm>
#include <vector>

extern ImGuiLogger g_imgui_logger;

struct HIPRTGeometry
{
	HIPRTGeometry() : m_hiprt_ctx(nullptr) {}
	HIPRTGeometry(hiprtContext ctx) : m_hiprt_ctx(ctx) {}

	~HIPRTGeometry()
	{
		if (m_mesh.triangleIndices)
		{
			GPUMemoryTracker::unregister_allocation(m_mesh.triangleIndices);
			OROCHI_CHECK_ERROR(oroFree(reinterpret_cast<oroDeviceptr>(m_mesh.triangleIndices)));
		}

		if (m_mesh.trianglePairIndices)
		{
			GPUMemoryTracker::unregister_allocation(m_mesh.trianglePairIndices);
			OROCHI_CHECK_ERROR(oroFree(reinterpret_cast<oroDeviceptr>(m_mesh.trianglePairIndices)));
		}

		if (m_mesh.vertices && m_allow_free_mesh_vertices)
		{
			GPUMemoryTracker::unregister_allocation(m_mesh.vertices);
			OROCHI_CHECK_ERROR(oroFree(reinterpret_cast<oroDeviceptr>(m_mesh.vertices)));
		}

		if (m_geometry)
		{
			GPUMemoryTracker::unregister_allocation(m_geometry);
			HIPRT_CHECK_ERROR(hiprtDestroyGeometry(m_hiprt_ctx, m_geometry));
		}
	}

	HIPRTGeometry& operator=(HIPRTGeometry&& other) noexcept
	{
		std::swap(m_mesh, other.m_mesh);
		std::swap(m_geometry, other.m_geometry);
		std::swap(m_hiprt_ctx, other.m_hiprt_ctx);
		std::swap(m_allow_free_mesh_vertices, other.m_allow_free_mesh_vertices);

		return *this;
	}

	void upload_triangle_indices(const std::vector<int>& triangles_indices)
	{
		int triangle_count = triangles_indices.size() / 3;
		// Allocating and initializing the indices buffer
		m_mesh.triangleCount  = triangle_count;
		m_mesh.triangleStride = sizeof(int3_t);
		OROCHI_CHECK_ERROR(oroMalloc(reinterpret_cast<oroDeviceptr*>(&m_mesh.triangleIndices), triangle_count * sizeof(int3_t)));
		GPUMemoryTracker::register_allocation(m_mesh.triangleIndices, triangle_count * sizeof(int3_t));
		OROCHI_CHECK_ERROR(oroMemcpy(reinterpret_cast<oroDeviceptr>(m_mesh.triangleIndices), triangles_indices.data(), triangle_count * sizeof(int3_t),
									 oroMemcpyHostToDevice));

		if (triangle_count == 0)
			return;

		// Two triangle indices per BVH leaf, see compute_triangle_pairs()
		std::vector<unsigned int> triangle_pairs = compute_triangle_pairs(triangles_indices);
		size_t triangle_pairs_size				 = triangle_pairs.size() * sizeof(unsigned int);

		m_mesh.trianglePairCount = triangle_pairs.size() / 2;
		OROCHI_CHECK_ERROR(oroMalloc(reinterpret_cast<oroDeviceptr*>(&m_mesh.trianglePairIndices), triangle_pairs_size));
		GPUMemoryTracker::register_allocation(m_mesh.trianglePairIndices, triangle_pairs_size);
		OROCHI_CHECK_ERROR(
			oroMemcpy(reinterpret_cast<oroDeviceptr>(m_mesh.trianglePairIndices), triangle_pairs.data(), triangle_pairs_size, oroMemcpyHostToDevice));

		// Each leaf holds one or two triangles: the leaves that hold two are the triangle count minus the leaf count
		unsigned int paired_triangle_count = 2 * (triangle_count - m_mesh.trianglePairCount);
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "BVH triangle pairing: %u of %d triangles paired", paired_triangle_count,
								triangle_count);
	}

	/**
	 * Pairs the triangles that share an edge: HIPRT stores the two triangles of a pair in one BVH leaf, so a ray
	 * that reaches these triangles visits one leaf instead of two.
	 *
	 * Without pairs given, HIPRT pairs the triangles itself but only looks for the partner of a triangle among the
	 * 32 triangles around it in the index buffer: in an index buffer whose triangle order does not keep the neighbors of
	 * a triangle close (vertex-cache-optimized meshes for example), most triangles find no partner and stay alone in
	 * their leaf. The pairing below searches the whole mesh, whatever the triangle order.
	 *
	 * Returns two triangle indices per BVH leaf, in the layout of 'hiprtTriangleMeshPrimitive::trianglePairIndices':
	 * (triangle, partner) for a pair, (triangle, triangle) for a triangle without a partner
	 */
	static std::vector<unsigned int> compute_triangle_pairs(const std::vector<int>& triangles_indices)
	{
		unsigned int triangle_count = triangles_indices.size() / 3;

		unsigned int vertex_count = 0;
		for (int vertex_index : triangles_indices)
			vertex_count = std::max(vertex_count, static_cast<unsigned int>(vertex_index) + 1);

		// Triangles around each vertex, in compressed rows: the triangles around the vertex 'v' are
		// vertex_triangles[vertex_triangles_offsets[v]] to vertex_triangles[vertex_triangles_offsets[v + 1] - 1]
		std::vector<unsigned int> vertex_triangles_offsets(vertex_count + 1, 0);
		for (int vertex_index : triangles_indices)
			vertex_triangles_offsets[vertex_index + 1]++;

		for (unsigned int vertex_index = 0; vertex_index < vertex_count; vertex_index++)
			vertex_triangles_offsets[vertex_index + 1] += vertex_triangles_offsets[vertex_index];

		std::vector<unsigned int> vertex_triangles(triangles_indices.size());
		std::vector<unsigned int> vertex_triangles_write_positions(vertex_triangles_offsets.begin(), vertex_triangles_offsets.end() - 1);
		for (unsigned int corner_index = 0; corner_index < triangles_indices.size(); corner_index++)
			vertex_triangles[vertex_triangles_write_positions[triangles_indices[corner_index]]++] = corner_index / 3;

		std::vector<unsigned char> triangle_has_leaf(triangle_count, 0);
		std::vector<unsigned int> triangle_pairs;
		triangle_pairs.reserve(triangle_count * 2);

		// Greedy pairing in triangle order: when a triangle is reached, every triangle before it already
		// has its leaf, so its partner is always a triangle after it
		for (unsigned int triangle_index = 0; triangle_index < triangle_count; triangle_index++)
		{
			if (triangle_has_leaf[triangle_index])
				continue;

			triangle_has_leaf[triangle_index] = 1;

			unsigned int partner_index =
				find_triangle_partner(triangles_indices, vertex_triangles_offsets, vertex_triangles, triangle_has_leaf, triangle_index);
			triangle_has_leaf[partner_index] = 1;

			triangle_pairs.push_back(triangle_index);
			triangle_pairs.push_back(partner_index);
		}

		return triangle_pairs;
	}

	/**
	 * Returns the triangle with the smallest index among the triangles without a BVH leaf that share an edge with the
	 * triangle 'triangle_index', or 'triangle_index' itself if there is none. The smallest index keeps the pairs of an
	 * index buffer that already stores the two triangles of a quad one after the other.
	 *
	 * The partner must share exactly two vertex indices: HIPRT builds the pair from the four distinct vertices of
	 * the two triangles (see 'tryPairTriangles()' in HIPRT), so degenerate triangles (a vertex index repeated) and
	 * duplicated triangles (three shared vertex indices) are never paired
	 */
	static unsigned int find_triangle_partner(const std::vector<int>& triangles_indices,
											  const std::vector<unsigned int>& vertex_triangles_offsets,
											  const std::vector<unsigned int>& vertex_triangles,
											  const std::vector<unsigned char>& triangle_has_leaf,
											  unsigned int triangle_index)
	{
		if (is_triangle_degenerate(triangles_indices, triangle_index))
			return triangle_index;

		unsigned int partner_index = triangle_index;

		// A triangle that shares an edge holds two of the three vertices of the triangle, so at least
		// one of its first two vertices: the triangles around the third vertex are not needed
		for (unsigned int corner = 0; corner < 2; corner++)
		{
			int corner_vertex_index = triangles_indices[triangle_index * 3 + corner];
			for (unsigned int neighbor_position = vertex_triangles_offsets[corner_vertex_index];
				 neighbor_position < vertex_triangles_offsets[corner_vertex_index + 1]; neighbor_position++)
			{
				unsigned int neighbor_index = vertex_triangles[neighbor_position];
				if (triangle_has_leaf[neighbor_index])
					continue;

				if (count_shared_vertex_indices(triangles_indices, triangle_index, neighbor_index) == 2 &&
					!is_triangle_degenerate(triangles_indices, neighbor_index))
				{
					// The triangles around a vertex are stored by increasing index: the first candidate
					// is the smallest one around this vertex
					if (partner_index == triangle_index || neighbor_index < partner_index)
						partner_index = neighbor_index;

					break;
				}
			}
		}

		return partner_index;
	}

	/**
	 * Returns how many vertex indices of the triangle 'triangle_index' are also vertex indices of the triangle 'other_triangle_index'
	 */
	static unsigned int count_shared_vertex_indices(const std::vector<int>& triangles_indices, unsigned int triangle_index, unsigned int other_triangle_index)
	{
		unsigned int shared_count = 0;

		for (unsigned int corner = 0; corner < 3; corner++)
		{
			int vertex_index = triangles_indices[triangle_index * 3 + corner];
			if (vertex_index == triangles_indices[other_triangle_index * 3 + 0] || vertex_index == triangles_indices[other_triangle_index * 3 + 1] ||
				vertex_index == triangles_indices[other_triangle_index * 3 + 2])
				shared_count++;
		}

		return shared_count;
	}

	static bool is_triangle_degenerate(const std::vector<int>& triangles_indices, unsigned int triangle_index)
	{
		int vertex_A_index = triangles_indices[triangle_index * 3 + 0];
		int vertex_B_index = triangles_indices[triangle_index * 3 + 1];
		int vertex_C_index = triangles_indices[triangle_index * 3 + 2];

		return vertex_A_index == vertex_B_index || vertex_B_index == vertex_C_index || vertex_C_index == vertex_A_index;
	}

	std::vector<int> download_triangle_indices()
	{
		if (m_mesh.vertices != nullptr)
			return OrochiBuffer<int>::download_data(reinterpret_cast<int*>(m_mesh.triangleIndices), m_mesh.triangleCount * 3);

		return std::vector<int>();
	}

	void upload_vertices_positions(const std::vector<float3_t>& vertices_positions)
	{
		// Allocating and initializing the vertices positions buiffer
		m_mesh.vertexCount	= vertices_positions.size();
		m_mesh.vertexStride = sizeof(float3_t);
		OROCHI_CHECK_ERROR(oroMalloc(reinterpret_cast<oroDeviceptr*>(&m_mesh.vertices), m_mesh.vertexCount * sizeof(float3_t)));
		GPUMemoryTracker::register_allocation(m_mesh.vertices, m_mesh.vertexCount * sizeof(float3_t));
		OROCHI_CHECK_ERROR(oroMemcpy(reinterpret_cast<oroDeviceptr>(m_mesh.vertices), vertices_positions.data(), m_mesh.vertexCount * sizeof(float3_t),
									 oroMemcpyHostToDevice));
	}

	void copy_vertices_positions_from(const HIPRTGeometry& other_geometry)
	{
		m_mesh.vertexCount	= other_geometry.m_mesh.vertexCount;
		m_mesh.vertexStride = other_geometry.m_mesh.vertexStride;
		m_mesh.vertices		= other_geometry.m_mesh.vertices;
		// This structure is not going to free the mesh vertices because it is
		// managed by another HIPRTGeometry
		m_allow_free_mesh_vertices = false;
	}

	std::vector<float3_t> download_vertices_positions()
	{
		if (m_mesh.vertices != nullptr)
			return OrochiBuffer<float3_t>::download_data(reinterpret_cast<float3_t*>(m_mesh.vertices), m_mesh.vertexCount);

		return std::vector<float3_t>();
	}

	void log_bvh_building(hiprtBuildFlags build_flags)
	{
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "Compiling BVH building kernels & building scene BVH...");
	}

	void build_bvh(hiprtBuildFlags build_flags, bool do_compaction, bool disable_spatial_splits_on_OOM, oroStream_t build_stream)
	{
		auto start = std::chrono::high_resolution_clock::now();

		if (m_mesh.vertexCount == 0 || m_mesh.triangleCount == 0)
			// No BVH to build
			return;

		// The BVH can be rebuilt from the UI, outside of the scene loading
		GPUMemoryCategoryScope memory_category_scope(GPUMemoryTracker::SCENE_BVH_CATEGORY);

		hiprtBuildOptions build_options;
		hiprtGeometryBuildInput geometry_build_input;
		size_t geometry_temp_size;
		hiprtDevicePtr geometry_temp;

		build_options.buildFlags = build_flags;

		do
		{
			geometry_build_input.type					= hiprtPrimitiveTypeTriangleMesh;
			geometry_build_input.primitive.triangleMesh = m_mesh;
			// Geom type 0 here
			geometry_build_input.geomType = 0;

			log_bvh_building(build_options.buildFlags);
			// Getting the buffer sizes for the construction of the BVH
			HIPRT_CHECK_ERROR(hiprtGetGeometryBuildTemporaryBufferSize(m_hiprt_ctx, geometry_build_input, build_options, geometry_temp_size));

			oroError_t error = oroMalloc(reinterpret_cast<oroDeviceptr*>(&geometry_temp), geometry_temp_size);
			if (error == oroErrorOutOfMemory && disable_spatial_splits_on_OOM)
			{
				if (build_options.buildFlags & hiprtBuildFlagBitDisableSpatialSplits)
				{
					// We already have disabled spatial splits and we still got an OOM error, so we can't build the BVH
					g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_WARNING,
											"Error while trying to build the BVH even without spatial splits... Aborting...");

					Debug::debugbreak();
				}

				build_options.buildFlags |= hiprtBuildFlagBitDisableSpatialSplits;

				g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_WARNING,
										"Out of memory while trying to build the BVH... Retrying without spatial splits. Tracing performance may suffer...");

				continue;
			}
			else
				OROCHI_CHECK_ERROR(error);

			if (m_geometry != nullptr)
			{
				GPUMemoryTracker::unregister_allocation(m_geometry);
				HIPRT_CHECK_ERROR(hiprtDestroyGeometry(m_hiprt_ctx, m_geometry));

				m_geometry = nullptr;
			}

			hiprtError error_create_geometry = hiprtCreateGeometry(m_hiprt_ctx, geometry_build_input, build_options, m_geometry);
			if (error_create_geometry == hiprtErrorOutOfDeviceMemory && disable_spatial_splits_on_OOM)
			{
				if (build_options.buildFlags & hiprtBuildFlagBitDisableSpatialSplits)
				{
					// We already have disabled spatial splits and we still got an OOM error, so we can't build the BVH
					g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_WARNING,
											"Error while trying to build the BVH even without spatial splits... Aborting...");

					Debug::debugbreak();
				}

				build_options.buildFlags |= hiprtBuildFlagBitDisableSpatialSplits;

				g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_WARNING,
										"Out of memory while trying to create the BVH... Retrying without spatial splits. Tracing performance may suffer...");

				OROCHI_CHECK_ERROR(oroFree(reinterpret_cast<oroDeviceptr>(geometry_temp)));
			}
			else if (error_create_geometry != hiprtSuccess)
			{
				g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_WARNING, "Error while trying to build the BVH... Aborting...");

				HIPRT_CHECK_ERROR(error_create_geometry);
			}
			else
				// Success
				break;
		} while (true);

		HIPRT_CHECK_ERROR(
			hiprtBuildGeometry(m_hiprt_ctx, hiprtBuildOperationBuild, geometry_build_input, build_options, geometry_temp, build_stream, m_geometry));
		OROCHI_CHECK_ERROR(oroFree(reinterpret_cast<oroDeviceptr>(geometry_temp)));

		if (do_compaction)
			HIPRT_CHECK_ERROR(hiprtCompactGeometry(m_hiprt_ctx, 0, m_geometry, m_geometry));

		// HIPRT allocates the BVH itself and doesn't expose its size: the size of the device allocation that
		// starts at the geometry pointer is the size of the BVH
		oroDeviceptr_t bvh_allocation_base = nullptr;
		size_t bvh_allocation_size		   = 0;
		OROCHI_CHECK_ERROR(oroMemGetAddressRange(&bvh_allocation_base, &bvh_allocation_size, reinterpret_cast<oroDeviceptr_t>(m_geometry)));
		GPUMemoryTracker::register_allocation(m_geometry, bvh_allocation_size);

		auto stop = std::chrono::high_resolution_clock::now();
		g_imgui_logger.add_line(ImGuiLoggerSeverity::IMGUI_LOGGER_INFO, "BVH built in %ldms",
								std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count());
	}

	hiprtContext m_hiprt_ctx		  = nullptr;
	hiprtTriangleMeshPrimitive m_mesh = { nullptr };
	// One geometry for the whole scene for now
	hiprtGeometry m_geometry = nullptr;

	bool m_allow_free_mesh_vertices = true;
};

struct HIPRTScene
{
	HIPRTGeometry whole_scene_BLAS;
	HIPRTGeometry emissive_triangles_BLAS;

	OrochiBuffer<float> triangle_areas;
	OrochiBuffer<float> triangle_average_emissive_luminance;
	OrochiBuffer<float> triangle_average_emissive_power_luminance;
	OrochiBuffer<unsigned char> has_vertex_normals;
	OrochiBuffer<float3_t> vertex_normals;
	OrochiBuffer<int> material_indices;
	OrochiBuffer<unsigned int> global_triangle_index_to_mesh_index;
	OrochiBuffer<DevicePackedTexturedMaterial> materials_buffer;

	// This vector contains true for a material that has a fully opaque base color texture.
	// Otherwise, the texture has some alpha transparency in it
	//
	// This vector isn't used on the GPU, it's only used by the CPU to basically remember which
	// materials had textures with some alpha in it
	std::vector<bool> material_has_opaque_base_color_texture;
	// Can be indexed by a material_id.
	//
	// If indexing this vector returns true, then the material is fully opaque
	// and there is no need to test alpha testing for it
	//
	// This is actually a vector of bools but manipulating bools is annoying so this
	// is unsigned char. But the value of the unsigned char is either 0 or 1
	//
	// CPU only: the GPU reads the per-triangle 'triangles_opaque_bitfield' built from it
	std::vector<unsigned char> material_opaque;
	// See RenderBuffers::triangles_opaque_bitfield
	OrochiBuffer<unsigned int> triangles_opaque_bitfield;
	// CPU copy of 'material_indices', used to compute 'triangles_opaque_bitfield' again when the opacity of a material changes
	std::vector<int> host_material_indices;

	unsigned int emissive_triangles_count = 0;
	unsigned int total_triangle_count	  = 0;
	OrochiBuffer<int> emissive_triangles_primitive_indices;
	OrochiBuffer<int> emissive_triangles_indices_and_emissive_textures;

	// Vector to keep the textures data alive otherwise the OrochiTexture objects would
	// be destroyed which means that the underlying textures would be destroyed
	std::vector<OrochiTexture> orochi_materials_textures;
	OrochiBuffer<oroTextureObject_t> gpu_materials_textures;
	OrochiBuffer<float2_t> texcoords_buffer;
};

#endif // #ifndef HIPRT_SCENE_H

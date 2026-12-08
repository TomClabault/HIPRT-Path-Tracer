/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_INTERSECT_H
#define DEVICE_INTERSECT_H

#include "Device/functions/FilterFunction.h"
#include "Device/includes/BSDFs/BSDFSampleHitInfo.h"
#include "Device/includes/BSDFs/Dispersion.h"
#include "Device/includes/FixIntellisense.h"
#include "Device/includes/Material.h"
#include "Device/includes/ONB.h"
#include "Device/includes/RayPayload.h"
#include "Device/includes/Sampling.h"
#include "Device/includes/Texture.h"
#include "Device/includes/TriangleStructures.h"

#include "HostDeviceCommon/Maths/Math.h"
#include "HostDeviceCommon/RenderData.h"

#ifdef __KERNELCC__

// This #if is necessary to avoid declaring 0 size arrays if the
// shared stack traversal sizes are 0
#if SharedStackBVHTraversalSize > 0
#define DECLARE_SHARED_STACK_BUFFER                                                                                                                            \
	__shared__ int shared_stack_cache[SharedStackBVHTraversalSize * KernelWorkgroupThreadCount];                                                               \
	hiprtSharedStackBuffer shared_stack_buffer                                                                                                                 \
	{                                                                                                                                                          \
		SharedStackBVHTraversalSize, shared_stack_cache                                                                                                        \
	}
#else // #if SharedStackBVHTraversalSize > 0
#define DECLARE_SHARED_STACK_BUFFER                                                                                                                            \
	shared_stack_buffer                                                                                                                                        \
	{                                                                                                                                                          \
		0, nullptr                                                                                                                                             \
	}
#endif // #if SharedStackBVHTraversalSize > 0

// Traversal hint of the any-hit (shadow ray) traversals. Shadow rays that are mostly occluded traverse the BVH faster with the shadow ray hint,
// which only changes the box traversal order: the visibility result is the same. A kernel whose shadow rays are mostly visible does not benefit
// and defines this macro to hiprtTraversalHintDefault before its includes (the kernels of the SPMIS union domain spatial reuse that trace rays,
// see SpatialSPMISUnionDomainShadowSplit.h).
// This must stay a compile-time constant: a per-ray hint value makes the compiler wrap every BVH intersection instruction in a loop
#ifndef SHADOW_RAY_TRAVERSAL_HINT
#define SHADOW_RAY_TRAVERSAL_HINT hiprtTraversalHintShadowRays
#endif

#if UseSharedStackBVHTraversal == KERNEL_OPTION_TRUE
#define CONSTRUCT_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal_variable_name, GPU_BVH_hiprtGeom)                                                                      \
	hiprtGeomTraversalClosestCustomStack<hiprtGlobalStack> traversal_variable_name(GPU_BVH_hiprtGeom, ray, global_stack, hiprtTraversalHintDefault, &payload,  \
																				   render_data.hiprt_function_table, 0)
#define CONSTRUCT_HIPRT_ANY_HIT_TRAVERSAL(traversal_variable_name, GPU_BVH_hiprtGeom)                                                                          \
	hiprtGeomTraversalAnyHitCustomStack<hiprtGlobalStack> traversal_variable_name(GPU_BVH_hiprtGeom, ray, global_stack, SHADOW_RAY_TRAVERSAL_HINT, &payload,   \
																				  render_data.hiprt_function_table, 0)
#else // #if UseSharedStackBVHTraversal == KERNEL_OPTION_TRUE
#define CONSTRUCT_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal_variable_name, GPU_BVH_hiprtGeom)                                                                      \
	hiprtGeomTraversalClosest traversal_variable_name(GPU_BVH_hiprtGeom, ray, hiprtTraversalHintDefault, &payload, render_data.hiprt_function_table, 0);
#define CONSTRUCT_HIPRT_ANY_HIT_TRAVERSAL(traversal_variable_name, GPU_BVH_hiprtGeom)                                                                          \
	hiprtGeomTraversalAnyHit traversal_variable_name(GPU_BVH_hiprtGeom, ray, SHADOW_RAY_TRAVERSAL_HINT, &payload, render_data.hiprt_function_table, 0);
#endif // #if UseSharedStackBVHTraversal == KERNEL_OPTION_TRUE

#define DECLARE_HIPRT_CLOSEST_ANY_HIT_COMMON(render_data, GPU_BVH_hiprtGeom, ray, last_hit_primitive_index, random_number_generator)                           \
	/* Payload for the alpha testing filter function */                                                                                                        \
	FilterFunctionPayload payload;                                                                                                                             \
	payload.render_data				= &render_data;                                                                                                            \
	payload.random_number_generator = &random_number_generator;                                                                                                \
	/* Filling the payload with the last hit primitive index to avoid self intersections */                                                                    \
	/* (avoid that the ray intersects the triangle it is currently sitting on) */                                                                              \
	payload.last_hit_primitive_index = last_hit_primitive_index;                                                                                               \
	payload.simplified_light_ray	 = GPU_BVH_hiprtGeom == render_data.light_GPU_BVH;                                                                         \
                                                                                                                                                               \
	DECLARE_SHARED_STACK_BUFFER;                                                                                                                               \
	hiprtGlobalStack global_stack(render_data.global_traversal_stack_buffer, shared_stack_buffer)

#define DECLARE_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal_variable_name, render_data, GPU_BVH_hiprtGeom, ray, last_hit_primitive_index, random_number_generator)   \
	DECLARE_HIPRT_CLOSEST_ANY_HIT_COMMON(render_data, GPU_BVH_hiprtGeom, ray, last_hit_primitive_index, random_number_generator);                              \
	CONSTRUCT_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal_variable_name, GPU_BVH_hiprtGeom)

#define DECLARE_HIPRT_ANY_HIT_TRAVERSAL(traversal_variable_name, render_data, GPU_BVH_hiprtGeom, ray, last_hit_primitive_index, random_number_generator)       \
	DECLARE_HIPRT_CLOSEST_ANY_HIT_COMMON(render_data, GPU_BVH_hiprtGeom, ray, last_hit_primitive_index, random_number_generator);                              \
	CONSTRUCT_HIPRT_ANY_HIT_TRAVERSAL(traversal_variable_name, GPU_BVH_hiprtGeom)

#endif // #ifdef __KERNELCC__

/* References:
 *
 * [1] [Foundations of Game Engine Development: Rendering - Tangent/Bitangent calculation] http://foundationsofgameenginedev.com/#fged2
 */
HIPRT_DEVICE float3_t normal_mapping(const HIPRTRenderData& render_data,
									 int normal_map_texture_index,
									 TriangleIndices triangle_vertex_indices,
									 TriangleTexcoords& texcoords,
									 const float2_t& interpolated_texcoords,
									 const float3_t& surface_normal)
{
	// Calculating tangents and bitangents aligned with texture U and V coordinates
	float2_t P0_texcoords = texcoords.x;
	float2_t P1_texcoords = texcoords.y;
	float2_t P2_texcoords = texcoords.z;

	float2_t delta_P1P0_texcoords = P1_texcoords - P0_texcoords;
	float2_t delta_P2P0_texcoords = P2_texcoords - P0_texcoords;

	float3_t P0 = render_data.buffers.vertices_positions[triangle_vertex_indices.x];
	float3_t P1 = render_data.buffers.vertices_positions[triangle_vertex_indices.y];
	float3_t P2 = render_data.buffers.vertices_positions[triangle_vertex_indices.z];

	float3_t edge_P0P1 = P1 - P0;
	float3_t edge_P0P2 = P2 - P0;

	// To counter degenerate UVs
	constexpr float det_bias = 1.0e-6f;
	float det				 = delta_P1P0_texcoords.x * delta_P2P0_texcoords.y - delta_P1P0_texcoords.y * delta_P2P0_texcoords.x + det_bias;
	// Check if the det isn't too low to avoid degenerate geometries that can then cause NaNs
	float det_inverse = 1.0f / det;

	float3_t T = (edge_P0P1 * delta_P2P0_texcoords.y - edge_P0P2 * delta_P1P0_texcoords.y) * det_inverse;
	float3_t B = (edge_P0P2 * delta_P1P0_texcoords.x - edge_P0P1 * delta_P2P0_texcoords.x) * det_inverse;
	if (hippt::length2(T) < 1.0e-6f || hippt::length2(B) < 1.0e-6f)
		// The tangent or the bitangent is degenerate
		return surface_normal;

	ColorRGB32F normal = sample_texture_rgb_8bits(render_data.buffers.material_textures, interpolated_texcoords, normal_map_texture_index, /* is_srgb */ false);
	// Bringing the normal in [-x, x]. x doesn't really matter since we normalize the result anyway
	normal -= ColorRGB32F(0.5f);

	float3_t normal_tangent_space = hippt::normalize(make_float3(normal.r, normal.g, normal.b));

	return local_to_world_frame(hippt::normalize(T), hippt::normalize(B), surface_normal, normal_tangent_space);
}

HIPRT_DEVICE float3_t get_shading_normal(const HIPRTRenderData& render_data,
										 const float3_t& geometric_normal,
										 TriangleIndices triangle_vertex_indices,
										 TriangleTexcoords triangle_texcoords,
										 int primitive_index,
										 const float2_t& uv,
										 const float2_t& interpolated_texcoords)
{
	if (!render_data.render_settings.do_normal_mapping)
		return geometric_normal;

	// Do smooth shading first if we have vertex normals
	float3_t surface_normal;
	if (render_data.buffers.has_vertex_normals[triangle_vertex_indices.x])
		// Smooth normal available for the triangle
		surface_normal = hippt::normalize(uv_interpolate(triangle_vertex_indices, render_data.buffers.vertex_normals, uv));
	else
		surface_normal = geometric_normal;

	// Do normal mapping if we have a normal map
	int material_index = render_data.buffers.material_indices[primitive_index];

	unsigned short int normal_map_texture_index = render_data.buffers.materials_buffer[material_index].get_normal_map_texture_index();
	if (normal_map_texture_index != MaterialConstants::NO_TEXTURE)
		surface_normal =
			normal_mapping(render_data, normal_map_texture_index, triangle_vertex_indices, triangle_texcoords, interpolated_texcoords, surface_normal);

	return surface_normal;
}

/**
 * Flips the surface normals if necessary such that they are facing us.
 *
 * The normals are only flipped if some conditions are met, read the
 * comment in the function for more details
 */
HIPRT_DEVICE void fix_backfacing_normals(HitInfo& hit_info, const float3_t& view_direction)
{
	if (hippt::dot(view_direction, hit_info.geometric_normal) < 0.0f)
	{
		// The geometry isn't front-facing

		hit_info.geometric_normal *= -1.0f;
		hit_info.shading_normal *= -1.0f;
		hit_info.geometry_backfacing = true;
	}
	else
		hit_info.geometry_backfacing = false;

	if (hippt::dot(view_direction, hit_info.shading_normal) < 0.0f)
		// Flipping the normal such that the view direction isn't below the shading hemisphere anymore
		hit_info.shading_normal *= -1.0f;

	// Now ensuring that a perfectly reflected direction (about the shading normal) doesn't go below the *geometric* surface
	float3_t perfect_reflected_direction = reflect_ray(view_direction, hit_info.shading_normal);
	if (hippt::dot(perfect_reflected_direction, hit_info.geometric_normal) <= 0.0f)
	{
		// The perfectly reflected direction *is* below the geometric normal,
		// we're going to pull the shading normal towards the geometric normal such that
		// the perfectly reflected direction now is just an epsilon above the surface
		//
		// This is done by first computing a new reflected direction that is just above the surface
		// and then recomputing the new shading normal as the half vector between the new reflect direction
		// and the view direction

		constexpr float epsilon = 0.01f;

		perfect_reflected_direction -=
			hippt::normalize((hippt::dot(perfect_reflected_direction, hit_info.geometric_normal) - epsilon) * hit_info.geometric_normal);

		// The new shading normal is the half vector between the pulled up reflected direction
		// and the view direction
		hit_info.shading_normal = hippt::normalize(view_direction + perfect_reflected_direction);
	}
}

// Inlining attribute of get_surface_normals_at_point() below, left to the compiler by default. A kernel chooses it by defining
// SURFACE_NORMALS_AT_POINT_INLINING before it includes this file.
//
// Called out of line, the function receives the point, its texcoords, the view direction and the hit by reference: the caller keeps them in
// scratch memory, written before the call and read back after it. HIPRT_FORCEINLINE avoids that traffic, with one copy of the function per call
// site of the kernel
#ifndef SURFACE_NORMALS_AT_POINT_INLINING
#define SURFACE_NORMALS_AT_POINT_INLINING
#endif

/**
 * Computes the geometric and shading normals of the surface at 'point', a point of the triangle 'primitive_index', as trace_main_path_ray() computes
 * them for a hit at that point seen from 'view_direction' (pointing away from the surface): full precision normals, not the quantized normals of a
 * G-buffer or of a ReSTIR reservoir.
 *
 * 'interpolated_texcoords' are the texcoords of the surface at 'point' (normal mapping)
 */
HIPRT_DEVICE SURFACE_NORMALS_AT_POINT_INLINING void get_surface_normals_at_point(const HIPRTRenderData& render_data,
																				 int primitive_index,
																				 const float3_t& point,
																				 const float2_t& interpolated_texcoords,
																				 const float3_t& view_direction,
																				 HitInfo& out_hit_info)
{
	TriangleIndices triangle_vertex_indices = load_triangle_vertex_indices(render_data.buffers.triangles_indices, primitive_index);
	TriangleTexcoords triangle_texcoords	= load_triangle_texcoords(render_data.buffers.texcoords, triangle_vertex_indices);

	float3_t vertex_A = render_data.buffers.vertices_positions[triangle_vertex_indices.x];
	float3_t vertex_B = render_data.buffers.vertices_positions[triangle_vertex_indices.y];
	float3_t vertex_C = render_data.buffers.vertices_positions[triangle_vertex_indices.z];

	float3_t edge_AB	= vertex_B - vertex_A;
	float3_t edge_AC	= vertex_C - vertex_A;
	float3_t A_to_point = point - vertex_A;

	// Barycentric coordinates of the point with the convention of the 'uv' of a hit (uv_interpolate()): weights of the vertices B and C
	float dot_AB_AB			  = hippt::dot(edge_AB, edge_AB);
	float dot_AB_AC			  = hippt::dot(edge_AB, edge_AC);
	float dot_AC_AC			  = hippt::dot(edge_AC, edge_AC);
	float dot_point_AB		  = hippt::dot(A_to_point, edge_AB);
	float dot_point_AC		  = hippt::dot(A_to_point, edge_AC);
	float determinant_inverse = 1.0f / (dot_AB_AB * dot_AC_AC - dot_AB_AC * dot_AB_AC);

	float2_t barycentric_coordinates = make_float2((dot_AC_AC * dot_point_AB - dot_AB_AC * dot_point_AC) * determinant_inverse,
												   (dot_AB_AB * dot_point_AC - dot_AB_AC * dot_point_AB) * determinant_inverse);

	out_hit_info.geometric_normal = hippt::normalize(hippt::cross(edge_AB, edge_AC));
	out_hit_info.shading_normal	  = get_shading_normal(render_data, out_hit_info.geometric_normal, triangle_vertex_indices, triangle_texcoords, primitive_index,
													   barycentric_coordinates, interpolated_texcoords);

	fix_backfacing_normals(out_hit_info, view_direction);
}

/**
 * Texture coordinates of the surface at 'point', a point of the triangle 'primitive_index': the texcoords that trace_main_path_ray() interpolates for a
 * hit at that point, interpolated here with the barycentric coordinates of the point (those of get_surface_normals_at_point()) instead of the 'uv' of
 * the hit, for a point whose texcoords are not stored
 */
HIPRT_DEVICE float2_t get_texcoords_at_point(const HIPRTRenderData& render_data, int primitive_index, const float3_t& point)
{
	TriangleIndices triangle_vertex_indices = load_triangle_vertex_indices(render_data.buffers.triangles_indices, primitive_index);
	TriangleTexcoords triangle_texcoords	= load_triangle_texcoords(render_data.buffers.texcoords, triangle_vertex_indices);

	float3_t vertex_A = render_data.buffers.vertices_positions[triangle_vertex_indices.x];
	float3_t vertex_B = render_data.buffers.vertices_positions[triangle_vertex_indices.y];
	float3_t vertex_C = render_data.buffers.vertices_positions[triangle_vertex_indices.z];

	float3_t edge_AB	= vertex_B - vertex_A;
	float3_t edge_AC	= vertex_C - vertex_A;
	float3_t A_to_point = point - vertex_A;

	// Weights of the vertices B and C, the convention of uv_interpolate()
	float dot_AB_AB			  = hippt::dot(edge_AB, edge_AB);
	float dot_AB_AC			  = hippt::dot(edge_AB, edge_AC);
	float dot_AC_AC			  = hippt::dot(edge_AC, edge_AC);
	float dot_point_AB		  = hippt::dot(A_to_point, edge_AB);
	float dot_point_AC		  = hippt::dot(A_to_point, edge_AC);
	float determinant_inverse = 1.0f / (dot_AB_AB * dot_AC_AC - dot_AB_AC * dot_AB_AC);

	float2_t barycentric_coordinates = make_float2((dot_AC_AC * dot_point_AB - dot_AB_AC * dot_point_AC) * determinant_inverse,
												   (dot_AB_AB * dot_point_AC - dot_AB_AC * dot_point_AB) * determinant_inverse);

	return uv_interpolate(triangle_texcoords, barycentric_coordinates);
}

#ifndef __KERNELCC__
#include "Renderer/BVH.h"
HIPRT_DEVICE hiprtHit intersect_scene_cpu(
	const HIPRTRenderData& render_data, BVH* bvh, const hiprtRay& ray, int last_hit_primitive_index, Xorshift32Generator& random_number_generator)
{
	FilterFunctionPayload filter_function_payload;
	filter_function_payload.simplified_light_ray	= bvh == render_data.cpu_only.light_bvh;
	filter_function_payload.render_data				= &render_data;
	filter_function_payload.random_number_generator = &random_number_generator;
	// Filling the payload with the last hit primitive index to avoid self intersections
	// (avoid that the ray intersects the triangle it is currently sitting on)
	filter_function_payload.last_hit_primitive_index = last_hit_primitive_index;

	hiprtHit hiprtHit;
	bvh->intersect(ray, hiprtHit, &filter_function_payload);

	return hiprtHit;
}
#endif // #ifndef __KERNELCC__

// Inlining attribute of the two trace_main_path_ray() below, left to the compiler by default. A kernel chooses it by defining
// TRACE_MAIN_PATH_RAY_INLINING before it includes this file.
//
// Called out of line, the functions receive the ray payload (or its volume state), the hit and the random number generator by reference: the
// caller keeps them in scratch memory, written before the call and read back after it. HIPRT_FORCEINLINE avoids that traffic in a kernel that
// traces its main path rays from a single call site
#ifndef TRACE_MAIN_PATH_RAY_INLINING
#define TRACE_MAIN_PATH_RAY_INLINING
#endif

/**
 * Returns true if a hit was found, false otherwise
 */
HIPRT_DEVICE TRACE_MAIN_PATH_RAY_INLINING bool trace_main_path_ray(const HIPRTRenderData& render_data,
																   hiprtRay ray,
																   RayVolumeState& in_out_volume_state,
																   HitInfo& out_hit_info,
																   int last_hit_primitive_index,
																   Xorshift32Generator& random_number_generator)
{
#ifdef __KERNELCC__
	if (render_data.GPU_BVH == nullptr)
		// Empty scene --> no intersection
		return false;
#endif

	hiprtHit hit;
	int material_index;
	bool skipping_volume_boundary = false;

	do
	{
#ifdef __KERNELCC__
		DECLARE_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal, render_data, render_data.GPU_BVH, ray, last_hit_primitive_index, random_number_generator);

		hit = traversal.getNextHit();
#else
		hit = intersect_scene_cpu(render_data, render_data.cpu_only.bvh, ray, last_hit_primitive_index, random_number_generator);
#endif // #ifdef __KERNELCC__

		if (!hit.hasHit())
			return false;

		material_index					  = render_data.buffers.material_indices[hit.primID];
		unsigned char dielectric_priority = get_intersection_dielectric_priority(render_data, material_index);

		skipping_volume_boundary = in_out_volume_state.interior_stack.push(material_index, dielectric_priority, in_out_volume_state.incident_mat_index,
																		   in_out_volume_state.outgoing_mat_index, in_out_volume_state.inside_material);

		if (in_out_volume_state.inside_material)
			// If we're traveling inside a volume, accumulating the distance for Beer's law
			in_out_volume_state.distance_in_volume += hit.t;

		if (skipping_volume_boundary)
		{
			// If we're skipping, the boundary, the ray just keeps going on its way
			ray.origin				 = ray.origin + hit.t * ray.direction;
			last_hit_primitive_index = hit.primID;

			// Don't forget to increment the distance traveled
			// TODO: Are we not double counting the distance here and a few lines above (where we set the .t, .uv, .geometric_normal, ...)
			in_out_volume_state.distance_in_volume += hit.t;

			if (in_out_volume_state.inside_material)
				// We're inside and we're skipping the boundary. This means that we're leaving a dielectric by skipping it, popping
				in_out_volume_state.interior_stack.pop(true);
		}

	} while ((skipping_volume_boundary && hit.hasHit()));

	TriangleIndices triangle_vertex_indices = load_triangle_vertex_indices(render_data.buffers.triangles_indices, hit.primID);
	TriangleTexcoords triangle_texcoords	= load_triangle_texcoords(render_data.buffers.texcoords, triangle_vertex_indices);

	out_hit_info.inter_point	 = ray.origin + hit.t * ray.direction;
	out_hit_info.primitive_index = hit.primID;
	out_hit_info.texcoords		 = uv_interpolate(triangle_texcoords, hit.uv);
	// TODO hit.normal is in object space, this simple approach will not work if using
	// multiple-levels BVH (TLAS/BLAS). We'll have to  transform by the BLAS transform
	out_hit_info.geometric_normal = hippt::normalize(hit.normal);
	out_hit_info.shading_normal =
		get_shading_normal(render_data, out_hit_info.geometric_normal, triangle_vertex_indices, triangle_texcoords, hit.primID, hit.uv, out_hit_info.texcoords);
	out_hit_info.t = hit.t;

	fix_backfacing_normals(out_hit_info, -ray.direction);

	return hit.hasHit();
}

HIPRT_DEVICE TRACE_MAIN_PATH_RAY_INLINING bool trace_main_path_ray(const HIPRTRenderData& render_data,
																   hiprtRay ray,
																   RayPayload& in_out_ray_payload,
																   HitInfo& out_hit_info,
																   int last_hit_primitive_index,
																   Xorshift32Generator& random_number_generator)
{
	bool intersection_found =
		trace_main_path_ray(render_data, ray, in_out_ray_payload.volume_state, out_hit_info, last_hit_primitive_index, random_number_generator);
	if (!intersection_found)
		return false;

	int material_index			= render_data.buffers.material_indices[out_hit_info.primitive_index];
	in_out_ray_payload.material = get_intersection_material(render_data, material_index, out_hit_info.texcoords);

	if (in_out_ray_payload.material.dispersion_scale > 0.0f && in_out_ray_payload.material.specular_transmission > 0.0f &&
		in_out_ray_payload.volume_state.sampled_wavelength == 0.0f)
		// If we hit a dispersive material, we sample the wavelength that will be used
		// for computing the wavelength dependent IORs used for dispersion
		//
		// We're also not re-doing the sampling if a wavelength has already been sampled for that path
		//
		// Negating the wavelength to indicate that the throughput filter of the wavelength
		// hasn't been applied yet (applied in principled_glass_eval())
		in_out_ray_payload.volume_state.sampled_wavelength = -sample_wavelength_uniformly(random_number_generator);

	return true;
}

/**
 * Returns true if in shadow (a hit was found before 't_max' distance)
 * Returns false if unoccluded
 */
HIPRT_DEVICE bool evaluate_shadow_ray_occluded(
	const HIPRTRenderData& render_data, hiprtRay ray, float t_max, int last_hit_primitive_index, Xorshift32Generator& random_number_generator)
{
#ifdef __KERNELCC__
	if (render_data.GPU_BVH == nullptr)
		// Empty scene --> no intersection
		return false;
#endif

#ifdef __KERNELCC__
	ray.maxT = t_max - 1.0e-4f;

	DECLARE_HIPRT_ANY_HIT_TRAVERSAL(traversal, render_data, render_data.GPU_BVH, ray, last_hit_primitive_index, random_number_generator);

	hiprtHit shadow_ray_hit = traversal.getNextHit();
	if (!shadow_ray_hit.hasHit())
		return false;

	return true;
#else  // #ifdef __KERNELCC__
	float alpha = 1.0f;
	// The total distance of our ray. Incremented after each hit
	// (we may find multiple hits if we hit transparent texture
	// and keep intersecting the scene)
	float cumulative_t = 0.0f;

	hiprtHit hit;

	do
	{
		// We should use ray tracing filter functions here instead of re-tracing new rays
		hit = intersect_scene_cpu(render_data, render_data.cpu_only.bvh, ray, last_hit_primitive_index, random_number_generator);
		if (!hit.hasHit())
			return false;

		if (render_data.render_settings.do_alpha_testing)
			alpha = get_hit_base_color_alpha(render_data, hit);
		else
			alpha = 1.0f;

		// Next ray origin
		ray.origin = ray.origin + ray.direction * hit.t;
		cumulative_t += hit.t;

		// We keep going as long as the alpha is < 1.0f meaning that we hit texture transparency
	} while (alpha < 1.0f && cumulative_t < t_max - 1.0e-4f);

	// If we found a hit and that it is close enough
	return hit.hasHit() && cumulative_t < t_max - 1.0e-4f;
#endif // __KERNELCC__ // #ifdef __KERNELCC__
}

/**
 * Returns true if in shadow (a hit was found before 't_max' distance
 * Returns false if unoccluded
 *
 * This function also uses NEE++ if enabled in the kernel options and this
 * function can update the visibility map of NEE++ if enabled in 'render_data.nee_plus_plus'
 */
HIPRT_DEVICE bool evaluate_shadow_ray_nee_plus_plus(HIPRTRenderData& render_data,
													hiprtRay ray,
													float t_max,
													int last_hit_primitive_index,
													NEEPlusPlusContext& nee_plus_plus_context,
													Xorshift32Generator& random_number_generator)
{
	bool shadow_ray_occluded = evaluate_shadow_ray_occluded(render_data, ray, t_max, last_hit_primitive_index, random_number_generator);

	// We may still want to update the visibility map
	if (render_data.nee_plus_plus.m_update_visibility_map && DirectLightUseNEEPlusPlus == KERNEL_OPTION_TRUE)
	{
		unsigned int nee_plus_plus_hash_grid_cell_index = render_data.nee_plus_plus.get_visibility_map_index(nee_plus_plus_context, render_data.current_camera);

		render_data.nee_plus_plus.accumulate_visibility(!shadow_ray_occluded, nee_plus_plus_hash_grid_cell_index);
	}

	return shadow_ray_occluded;
}

/**
 * This function shoots a BSDF ray in the BVH containing only the emissive triangles of the scene
 * This may be useful in some algorithms for increased performance
 *
 * Returns true if a hit was found, false otherwise
 */
HIPRT_DEVICE bool evaluate_bsdf_light_sample_ray_simplified(const HIPRTRenderData& render_data,
															hiprtRay ray,
															float t_max,
															BSDFLightSampleRayHitInfo& out_light_hit_info,
															int last_hit_primitive_index,
															Xorshift32Generator& random_number_generator)
{
#ifdef __KERNELCC__
	if (render_data.light_GPU_BVH == nullptr)
		// Empty scene --> no intersection
		return false;
#endif

#ifdef __KERNELCC__
	ray.maxT = t_max - 1.0e-4f;

	DECLARE_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal, render_data, render_data.light_GPU_BVH, ray, last_hit_primitive_index, random_number_generator);

	hiprtHit shadow_ray_hit = traversal.getNextHit();
	if (!shadow_ray_hit.hasHit())
		return false;

	// If we're here, this means that we found a hit that is not
	// alpha-transparent with a distance < t_max so that's a hit and we're shadowed.

	// Reading the emission of the material
	int global_triangle_index  = render_data.buffers.emissive_triangles_primitive_indices_and_emissive_textures[shadow_ray_hit.primID];
	int material_index		   = render_data.buffers.material_indices[global_triangle_index];
	int emission_texture_index = render_data.buffers.materials_buffer[material_index].get_emission_texture_index();

	TriangleIndices triangle_vertex_indices = load_triangle_vertex_indices(render_data.buffers.triangles_indices, global_triangle_index);
	TriangleTexcoords triangle_texcoords	= load_triangle_texcoords(render_data.buffers.texcoords, triangle_vertex_indices);
	float2_t interpolated_texcoords			= uv_interpolate(triangle_texcoords, shadow_ray_hit.uv);

	if (emission_texture_index != MaterialConstants::NO_TEXTURE)
		out_light_hit_info.hit_emission = read_material_texture<ColorRGB32F>(render_data, interpolated_texcoords, emission_texture_index, false);
	// Getting the shading normal
	else
		out_light_hit_info.hit_emission = render_data.buffers.materials_buffer[material_index].get_raw_emission();
	out_light_hit_info.hit_emission *= render_data.buffers.materials_buffer[material_index].get_emission_strength();

	out_light_hit_info.hit_interpolated_texcoords = interpolated_texcoords;
	out_light_hit_info.hit_shading_normal		  = get_shading_normal(render_data, hippt::normalize(shadow_ray_hit.normal), triangle_vertex_indices,
																	   triangle_texcoords, global_triangle_index, shadow_ray_hit.uv, interpolated_texcoords);
	out_light_hit_info.hit_geometric_normal		  = hippt::normalize(shadow_ray_hit.normal);
	out_light_hit_info.hit_prim_index			  = global_triangle_index;
	out_light_hit_info.hit_material_index		  = material_index;
	out_light_hit_info.hit_distance				  = shadow_ray_hit.t;

	return true;
#else  // #ifdef __KERNELCC__
	float alpha = 1.0f;
	// The total distance of our ray. Incremented after each hit
	// (we may find multiple hits if we hit transparent texture
	// and keep intersecting the scene)
	float cumulative_t = 0.0f;

	int global_triangle_index_hit;
	hiprtHit shadow_ray_hit;

	do
	{
		// We should use ray tracing filter functions here instead of re-tracing new rays
		shadow_ray_hit = intersect_scene_cpu(render_data, render_data.cpu_only.light_bvh, ray, last_hit_primitive_index, random_number_generator);
		if (!shadow_ray_hit.hasHit())
			return false;

		global_triangle_index_hit = render_data.buffers.emissive_triangles_primitive_indices_and_emissive_textures[shadow_ray_hit.primID];

		if (render_data.render_settings.do_alpha_testing)
			alpha = get_hit_base_color_alpha(render_data, global_triangle_index_hit, shadow_ray_hit.uv);
		else
			alpha = 1.0f;

		// Next ray origin
		ray.origin = ray.origin + ray.direction * shadow_ray_hit.t;
		cumulative_t += shadow_ray_hit.t;

		// We keep going as long as the alpha is < 1.0f meaning that we hit texture transparency
	} while (alpha < 1.0f && cumulative_t < t_max - 1.0e-4f);

	bool hit_found = shadow_ray_hit.hasHit() && cumulative_t < t_max - 1.0e-4f;
	if (hit_found)
	{
		// If we found a hit and that it is close enough (hit_found conditions)

		int material_index		   = render_data.buffers.material_indices[global_triangle_index_hit];
		int emission_texture_index = render_data.buffers.materials_buffer[material_index].get_emission_texture_index();

		TriangleIndices triangle_vertex_indices = load_triangle_vertex_indices(render_data.buffers.triangles_indices, global_triangle_index_hit);
		TriangleTexcoords triangle_texcoords	= load_triangle_texcoords(render_data.buffers.texcoords, triangle_vertex_indices);
		float2_t interpolated_texcoords			= uv_interpolate(triangle_texcoords, shadow_ray_hit.uv);

		if (emission_texture_index != MaterialConstants::NO_TEXTURE)
			out_light_hit_info.hit_emission = read_material_texture<ColorRGB32F>(render_data, interpolated_texcoords, emission_texture_index, false);
		else
			out_light_hit_info.hit_emission = render_data.buffers.materials_buffer[material_index].get_raw_emission();
		out_light_hit_info.hit_emission *= render_data.buffers.materials_buffer[material_index].get_emission_strength();

		out_light_hit_info.hit_interpolated_texcoords = interpolated_texcoords;
		out_light_hit_info.hit_shading_normal		  = get_shading_normal(render_data, hippt::normalize(shadow_ray_hit.normal), triangle_vertex_indices,
																		   triangle_texcoords, global_triangle_index_hit, shadow_ray_hit.uv, interpolated_texcoords);
		out_light_hit_info.hit_geometric_normal		  = hippt::normalize(shadow_ray_hit.normal);
		out_light_hit_info.hit_prim_index			  = global_triangle_index_hit;
		out_light_hit_info.hit_material_index		  = material_index;
		out_light_hit_info.hit_distance				  = cumulative_t;

		return true;
	}
	else
		return false;
#endif // __KERNELCC__ // #ifdef __KERNELCC__
}

/**
 * Returns true if in shadow, false otherwise.
 *
 * Also, if a hit was found, outputs the emission of the material at the hit point in 'out_hit_emission'
 */
HIPRT_DEVICE bool evaluate_bsdf_light_sample_ray(const HIPRTRenderData& render_data,
												 hiprtRay ray,
												 float t_max,
												 BSDFLightSampleRayHitInfo& out_light_hit_info,
												 int last_hit_primitive_index,
												 Xorshift32Generator& random_number_generator)
{
#ifdef __KERNELCC__
	if (render_data.GPU_BVH == nullptr)
		// Empty scene --> no intersection
		return false;
#endif

#ifdef __KERNELCC__
	ray.maxT = t_max - 1.0e-4f;

	DECLARE_HIPRT_CLOSEST_HIT_TRAVERSAL(traversal, render_data, render_data.GPU_BVH, ray, last_hit_primitive_index, random_number_generator);

	hiprtHit shadow_ray_hit = traversal.getNextHit();
	if (!shadow_ray_hit.hasHit())
		return false;

	float hit_distance = shadow_ray_hit.t;
#else // #ifdef __KERNELCC__
	float alpha = 1.0f;
	// The total distance of our ray. Incremented after each hit
	// (we may find multiple hits if we hit transparent texture
	// and keep intersecting the scene)
	float cumulative_t = 0.0f;

	hiprtHit shadow_ray_hit;

	do
	{
		// We should use ray tracing filter functions here instead of re-tracing new rays
		shadow_ray_hit = intersect_scene_cpu(render_data, render_data.cpu_only.bvh, ray, last_hit_primitive_index, random_number_generator);
		if (!shadow_ray_hit.hasHit())
			return false;

		if (render_data.render_settings.do_alpha_testing)
			alpha = get_hit_base_color_alpha(render_data, shadow_ray_hit);
		else
			alpha = 1.0f;

		// Next ray origin
		ray.origin = ray.origin + ray.direction * shadow_ray_hit.t;
		cumulative_t += shadow_ray_hit.t;

		// We keep going as long as the alpha is < 1.0f meaning that we hit texture transparency
	} while (alpha < 1.0f && cumulative_t < t_max - 1.0e-4f);

	bool hit_found = shadow_ray_hit.hasHit() && cumulative_t < t_max - 1.0e-4f;
	if (!hit_found)
		return false;

	float hit_distance = cumulative_t;

#endif // #ifdef __KERNELCC__

	// If we're here, this means that we found a hit that is not
	// alpha-transparent with a distance < t_max so that's a hit and we're shadowed.

	// Reading the emission of the material
	int material_index		   = render_data.buffers.material_indices[shadow_ray_hit.primID];
	int emission_texture_index = render_data.buffers.materials_buffer[material_index].get_emission_texture_index();

	TriangleIndices triangle_vertex_indices = load_triangle_vertex_indices(render_data.buffers.triangles_indices, shadow_ray_hit.primID);
	TriangleTexcoords triangle_texcoords	= load_triangle_texcoords(render_data.buffers.texcoords, triangle_vertex_indices);
	float2_t interpolated_texcoords			= uv_interpolate(triangle_texcoords, shadow_ray_hit.uv);

	float emission_strength = render_data.buffers.materials_buffer[material_index].get_emission_strength();

	if (emission_texture_index != MaterialConstants::NO_TEXTURE)
		out_light_hit_info.hit_emission = read_material_texture<ColorRGB32F>(render_data, interpolated_texcoords, emission_texture_index, false);
	// Getting the shading normal
	else
		out_light_hit_info.hit_emission = render_data.buffers.materials_buffer[material_index].get_raw_emission();
	out_light_hit_info.hit_emission *= emission_strength;

	out_light_hit_info.hit_interpolated_texcoords = interpolated_texcoords;
	out_light_hit_info.hit_shading_normal		  = get_shading_normal(render_data, hippt::normalize(shadow_ray_hit.normal), triangle_vertex_indices,
																	   triangle_texcoords, shadow_ray_hit.primID, shadow_ray_hit.uv, interpolated_texcoords);
	out_light_hit_info.hit_geometric_normal		  = hippt::normalize(shadow_ray_hit.normal);
	out_light_hit_info.hit_prim_index			  = shadow_ray_hit.primID;
	out_light_hit_info.hit_material_index		  = material_index;
	out_light_hit_info.hit_distance				  = hit_distance;

	// Return shadowed
	return true;
}

HIPRT_DEVICE hiprtHit simple_closest_hit(const HIPRTRenderData& render_data,
										 hiprtRay ray,
										 int last_primitive_index,
										 Xorshift32Generator& random_number_generator)
{
	hiprtHit hit;

#ifdef __KERNELCC__
	// Payload for the alpha testing filter function
	FilterFunctionPayload payload;
	payload.render_data				 = &render_data;
	payload.random_number_generator	 = &random_number_generator;
	payload.last_hit_primitive_index = last_primitive_index;

#if UseSharedStackBVHTraversal == KERNEL_OPTION_TRUE
#if SharedStackBVHTraversalSize > 0
	// This if is necessary to avoid declaring 0 size arrays if the
	// shared stack traversal sizes are 0
	DECLARE_SHARED_STACK_BUFFER;
#else
	hiprtSharedStackBuffer shared_stack_buffer{ 0, nullptr };
#endif // #if SharedStackBVHTraversalSize > 0
	hiprtGlobalStack global_stack(render_data.global_traversal_stack_buffer, shared_stack_buffer);

	hiprtGeomTraversalClosestCustomStack<hiprtGlobalStack> traversal(render_data.GPU_BVH, ray, global_stack, hiprtTraversalHintDefault, &payload,
																	 render_data.hiprt_function_table, 0);
#else  // #if UseSharedStackBVHTraversal == KERNEL_OPTION_TRUE
	hiprtGeomTraversalClosest traversal(render_data.GPU_BVH, ray, hiprtTraversalHintDefault, &payload, render_data.hiprt_function_table, 0);
#endif // #if UseSharedStackBVHTraversal == KERNEL_OPTION_TRUE

	hit = traversal.getNextHit();
#else  // #ifdef __KERNELCC__
	hit = intersect_scene_cpu(render_data, render_data.cpu_only.bvh, ray, last_primitive_index, random_number_generator);
#endif // #ifdef __KERNELCC__

	return hit;
}

#endif // #ifndef DEVICE_INTERSECT_H

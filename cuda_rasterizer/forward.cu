/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */


#include <cmath> 
#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;


// Forward method for converting 2D scale and rotation to a
// 2D covariance matrix. Much simpler than 3D version.
// For 2D Gaussian: Σ = R * S * S^T * R^T
// where R is 2D rotation matrix and S is 2D scale matrix
__device__ float3 computeCov2D(const glm::vec2 scale, float mod, float rotation, const float* cov2D_precomp)
{
	// If precomputed, use it directly
	if (cov2D_precomp != nullptr)
	{
		return { cov2D_precomp[0], cov2D_precomp[1], cov2D_precomp[2] };
	}

	// Apply scale modifier
	float sx = mod * scale.x;
	float sy = mod * scale.y;

	// Compute rotation matrix elements
	// R = [cos(θ) -sin(θ)]
	//     [sin(θ)  cos(θ)]
	float cos_r = cos(rotation);
	float sin_r = sin(rotation);

	// Compute S * S^T (scale matrix squared)
	// S = [sx  0]
	//     [0  sy]
	// S * S^T = [sx^2    0  ]
	//           [0     sy^2]
	float sx2 = sx * sx;
	float sy2 = sy * sy;

	// Compute Σ = R * (S * S^T) * R^T
	// Expanding this for 2x2 case:
	float cov_xx = cos_r * cos_r * sx2 + sin_r * sin_r * sy2;
	float cov_xy = cos_r * sin_r * sx2 - cos_r * sin_r * sy2;
	float cov_yy = sin_r * sin_r * sx2 + cos_r * cos_r * sy2;

	// Apply low-pass filter: every Gaussian should be at least
	// one pixel wide/high.
	cov_xx += 0.3f;
	cov_yy += 0.3f;

	// Return as float3: (cov_xx, cov_xy, cov_yy)
	// This is the upper triangular part of the symmetric 2x2 matrix
	return { cov_xx, cov_xy, cov_yy };
}

// Perform initial steps for each Gaussian prior to rasterization.
// Now for 2D Gaussians - much simpler without 3D projection
__global__ void preprocessCUDA(int P,
	const float* means2D,
	const glm::vec2* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov2D_precomp,
	const int W, int H,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float3* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	// Get 2D position directly (no 3D projection needed)
	float2 p_2d = { means2D[2 * idx], means2D[2 * idx + 1] };

	// Simple bounds check - cull if outside image with some margin
	if (p_2d.x < -W * 0.1f || p_2d.x > W * 1.1f ||
	    p_2d.y < -H * 0.1f || p_2d.y > H * 1.1f)
	{
		if (prefiltered)
		{
			printf("Point is filtered although prefiltered is set. This shouldn't happen!");
			__trap();
		}
		return;
	}

	// Compute 2D covariance matrix directly from scale and rotation
	const float* cov2D_precomp_ptr = (cov2D_precomp != nullptr) ? (cov2D_precomp + idx * 3) : nullptr;
	float3 cov = computeCov2D(scales[idx], scale_modifier, rotations[idx], cov2D_precomp_ptr);

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles.
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));

	// For 2D Gaussians, depth can be index-based or user-provided
	// Using index as depth for now (painter's algorithm)
	float2 point_image = p_2d;
	uint2 rect_min, rect_max;
	getRect(point_image, my_radius, rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	// Store some useful helper data for the next steps.
	depths[idx] = (float)idx; // Use index as depth for 2D
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4
	conic_opacity[idx] = {conic.x, conic.y, conic.z};
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int C, int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float3* __restrict__ conic_opacity,
	uint32_t* __restrict__ n_contrib,
	float* __restrict__ out_color)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float3 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	uint32_t acc_alpha = 0;
	if (inside)
	{
		for (int ch = 0; ch < C; ch++){
			out_color[ch * H * W + pix_id] = 0;
		}
	}

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float3 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, exp(power));
			if (alpha < 1.0f / 100.0f)
				continue;
			acc_alpha += alpha;

			// Eq. (3) from 3D Gaussian splatting paper.
			if (inside)
			{
				for (int ch = 0; ch < C; ch++){
					out_color[ch * H * W + pix_id] += features[collected_id[j] * C + ch] * alpha;
				}
			}

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;

			if (acc_alpha > 1.f)
			{
				done = true;
				continue;
			}
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		n_contrib[pix_id] = last_contributor;
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int C, int W, int H,
	const float2* means2D,
	const float* intensity,
	const float3* conic_opacity,
	uint32_t* n_contrib,
	float* out_color)
{
	renderCUDA << <grid, block >> > (
		ranges,
		point_list,
		C, W, H,
		means2D,
		intensity,
		conic_opacity,
		n_contrib,
		out_color);
}

void FORWARD::preprocess(int P,
	const float* means2D,
	const glm::vec2* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov2D_precomp,
	const int W, int H,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float3* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA << <(P + 255) / 256, 256 >> > (
		P,
		means2D,
		scales,
		scale_modifier,
		rotations,
		cov2D_precomp,
		W, H,
		radii,
		points_xy_image,
		depths,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered
		);
}
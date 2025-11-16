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

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Convert gradients from conic (inverse covariance) to covariance
// This is needed because rendering uses conic but we need gradients w.r.t. covariance
__global__ void computeConicToCov2DCUDA(int P,
	const int* radii,
	const glm::vec2* scales,
	const float* rotations,
	const float scale_modifier,
	const float* cov2D_precomp,
	const float* dL_dconics,
	float* dL_dcov2D)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// Fetch gradients w.r.t. conic matrix
	float3 dL_dconic = { dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3] };

	// Recompute 2D covariance from forward pass
	float3 cov;
	if (cov2D_precomp != nullptr)
	{
		cov = { cov2D_precomp[3 * idx], cov2D_precomp[3 * idx + 1], cov2D_precomp[3 * idx + 2] };
	}
	else
	{
		float sx = scale_modifier * scales[idx].x;
		float sy = scale_modifier * scales[idx].y;
		float sx2 = sx * sx;
		float sy2 = sy * sy;
		float cos_r = cos(rotations[idx]);
		float sin_r = sin(rotations[idx]);

		cov.x = cos_r * cos_r * sx2 + sin_r * sin_r * sy2 + 0.3f;
		cov.y = cos_r * sin_r * sx2 - cos_r * sin_r * sy2;
		cov.z = sin_r * sin_r * sx2 + cos_r * cos_r * sy2 + 0.3f;
	}

	// Conic = inverse of covariance matrix
	// For 2x2 matrix: conic = [cov.z, -cov.y; -cov.y, cov.x] / det
	float a = cov.x;
	float b = cov.y;
	float c = cov.z;
	float denom = a * c - b * b;
	float denom2inv = 1.0f / ((denom * denom) + 0.0000001f);

	// Compute gradients of loss w.r.t. covariance matrix elements
	// given gradients w.r.t. conic (inverse) matrix
	float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
	if (denom2inv != 0)
	{
		dL_da = denom2inv * (-c * c * dL_dconic.x + 2 * b * c * dL_dconic.y + (denom - a * c) * dL_dconic.z);
		dL_dc = denom2inv * (-a * a * dL_dconic.z + 2 * a * b * dL_dconic.y + (denom - a * c) * dL_dconic.x);
		dL_db = denom2inv * 2 * (b * c * dL_dconic.x - (denom + 2 * b * b) * dL_dconic.y + a * b * dL_dconic.z);
	}

	dL_dcov2D[3 * idx + 0] = dL_da;
	dL_dcov2D[3 * idx + 1] = dL_db;
	dL_dcov2D[3 * idx + 2] = dL_dc;
}

// Backward pass for the conversion of 2D scale and rotation to a
// 2D covariance matrix. Much simpler than 3D version.
// Given dL/dcov, compute dL/dscale and dL/drotation
__device__ void computeCov2D_backward(int idx,
	const glm::vec2 scale,
	float mod,
	float rotation,
	const float* dL_dcov2D,
	glm::vec2* dL_dscales,
	float* dL_drotations)
{
	// Recompute forward pass values
	float sx = mod * scale.x;
	float sy = mod * scale.y;
	float sx2 = sx * sx;
	float sy2 = sy * sy;

	float cos_r = cos(rotation);
	float sin_r = sin(rotation);

	// Extract gradients w.r.t. 2D covariance matrix elements
	// dL_dcov2D is stored as [cov_xx, cov_xy, cov_yy] (upper triangular)
	float dL_dcov_xx = dL_dcov2D[0];
	float dL_dcov_xy = dL_dcov2D[1];
	float dL_dcov_yy = dL_dcov2D[2];

	// Gradients w.r.t. scale
	// d(cov_xx)/d(sx) = 2 * sx * cos_r^2
	// d(cov_yy)/d(sx) = 2 * sx * sin_r^2
	// d(cov_xy)/d(sx) = 2 * sx * cos_r * sin_r
	float dL_dsx = 2.0f * sx * (cos_r * cos_r * dL_dcov_xx +
	                             cos_r * sin_r * dL_dcov_xy +
	                             sin_r * sin_r * dL_dcov_yy);

	// d(cov_xx)/d(sy) = 2 * sy * sin_r^2
	// d(cov_yy)/d(sy) = 2 * sy * cos_r^2
	// d(cov_xy)/d(sy) = -2 * sy * cos_r * sin_r
	float dL_dsy = 2.0f * sy * (sin_r * sin_r * dL_dcov_xx -
	                             cos_r * sin_r * dL_dcov_xy +
	                             cos_r * cos_r * dL_dcov_yy);

	// Apply chain rule for scale modifier
	dL_dscales[idx].x = mod * dL_dsx;
	dL_dscales[idx].y = mod * dL_dsy;

	// Gradients w.r.t. rotation angle
	// d(cov_xx)/d(rotation) = -2*cos_r*sin_r*sx^2 + 2*cos_r*sin_r*sy^2
	// d(cov_yy)/d(rotation) = 2*cos_r*sin_r*sx^2 - 2*cos_r*sin_r*sy^2
	// d(cov_xy)/d(rotation) = (cos_r^2 - sin_r^2)*sx^2 - (cos_r^2 - sin_r^2)*sy^2
	float cos2_sin2 = cos_r * cos_r - sin_r * sin_r;
	float cos_sin = cos_r * sin_r;

	dL_drotations[idx] = 2.0f * cos_sin * (sy2 - sx2) * dL_dcov_xx +
	                      cos2_sin2 * (sx2 - sy2) * dL_dcov_xy +
	                      2.0f * cos_sin * (sx2 - sy2) * dL_dcov_yy;
}

// Backward pass of the preprocessing steps for 2D Gaussians
// Simpler than 3D version - no view matrix projection needed
template<int C>
__global__ void preprocessCUDA(
	int P,
	const int* radii,
	const glm::vec2* scales,
	const float* rotations,
	const float scale_modifier,
	const float3* dL_dmean2D,
	float* dL_dmeans2D,
	float* dL_dcov2D,
	glm::vec2* dL_dscale,
	float* dL_drot)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// For 2D Gaussians, mean gradients are direct (no projection)
	// Just copy the gradients
	dL_dmeans2D[2 * idx + 0] += dL_dmean2D[idx].x;
	dL_dmeans2D[2 * idx + 1] += dL_dmean2D[idx].y;

	// Compute gradient updates for scale and rotation from covariance gradients
	if (scales)
		computeCov2D_backward(idx, scales[idx], scale_modifier, rotations[idx],
		                      dL_dcov2D + 3 * idx, dL_dscale, dL_drot);
}

// Backward version of the rendering procedure.
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int C, int W, int H,
	const float2* __restrict__ points_xy_image,
	const float3* __restrict__ conic_opacity,
	const float* __restrict__ intensity,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dintensity)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float3 collected_conic_opacity[BLOCK_SIZE];

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	// Gradient of pixel coordinate w.r.t. normalized 
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 1.0;
	const float ddely_dy = 1.0;

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;

			// Compute blending values, as before.
			const float2 xy = collected_xy[j];
			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			const float3 con_o = collected_conic_opacity[j];
			const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			const float G = exp(power);
			const float alpha = min(0.99f, G);
			if (alpha < 1.0f / 100.0f)
				continue;

			const float dpixel_dintensity = alpha;

			// Propagate gradients to per-Gaussian colors and keep
			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
			// pair).
			float dL_dalpha = 0.0f;
			const int global_id = collected_id[j];
			for (int ch = 0; ch < C; ch++)
			{
				const float inten = intensity[global_id * C + i];
				const float dL_dchannel = dL_dpixels[ch * H * W + pix_id];
				dL_dalpha += inten * dL_dchannel;
				// Update the gradients w.r.t. color of the Gaussian. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				atomicAdd(&(dL_dintensity[global_id * C + ch]), dpixel_dintensity * dL_dchannel);
			}

			// Helpful reusable temporary variables
			const float dL_dG = dL_dalpha;
			const float gdx = G * d.x;
			const float gdy = G * d.y;
			const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
			const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

			// Update gradients w.r.t. 2D mean position of the Gaussian
			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);

			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
			atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG);
		}
	}
}

void BACKWARD::preprocess(
	int P,
	const int* radii,
	const glm::vec2* scales,
	const float* rotations,
	const float scale_modifier,
	const float* cov2D_precomp,
	const float3* dL_dmean2D,
	const float* dL_dconic,
	float* dL_dmean2D_out,
	float* dL_dcov2D,
	glm::vec2* dL_dscale,
	float* dL_drot)
{
	// Propagate gradients for the path of 2D conic matrix computation.
	// Convert gradients from conic (inverse) to covariance.
	computeConicToCov2DCUDA << <(P + 255) / 256, 256 >> > (
		P,
		radii,
		scales,
		rotations,
		scale_modifier,
		cov2D_precomp,
		dL_dconic,
		dL_dcov2D);

	// Propagate gradients for remaining steps: finish 2D mean gradients,
	// propagate 2D covariance matrix gradients to scale and rotation.
	preprocessCUDA<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
		P,
		radii,
		scales,
		rotations,
		scale_modifier,
		dL_dmean2D,
		dL_dmean2D_out,
		dL_dcov2D,
		dL_dscale,
		dL_drot);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int C, int W, int H,
	const float2* means2D,
	const float3* conic_opacity,
	const float* intensity,
	const uint32_t* n_contrib,
	const float* dL_dpixels,
	float3* dL_dmean2D,
	float4* dL_dconic2D,
	float* dL_dintensity)
{
	renderCUDA << <grid, block >> >(
		ranges,
		point_list,
		C, W, H,
		means2D,
		conic_opacity,
		intensity,
		n_contrib,
		dL_dpixels,
		dL_dmean2D,
		dL_dconic2D,
		dL_dintensity
		);
}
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

#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include <fstream>
#include <string>
#include <functional>

#include <cuda_runtime.h>

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& means2D,
    const torch::Tensor& intensity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov2D_precomp,
	const int image_channel,
    const int image_height,
    const int image_width,
	const bool prefiltered,
	const bool debug)
{
  if (means2D.ndimension() != 2 || means2D.size(1) != 2) {
    AT_ERROR("means2D must have dimensions (num_points, 2)");
  }

  if (scales.ndimension() != 2 || scales.size(1) != 2) {
    AT_ERROR("scales must have dimensions (num_points, 2)");
  }

  if (rotations.ndimension() != 1) {
    AT_ERROR("rotations must have dimensions (num_points,) for 2D Gaussians");
  }

  cudaSetDevice(means2D.device().index());

  const int P = means2D.size(0);
  const int C = image_channel;
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means2D.options().dtype(torch::kInt32);
  auto float_opts = means2D.options().dtype(torch::kFloat32);

  torch::Tensor out_intensity = torch::full({C, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, means2D.options().dtype(torch::kInt32));

  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  int rendered = 0;
  if(P != 0)
  {
	  rendered = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P,
		C, W, H,
		means2D.contiguous().data<float>(),
		intensity.contiguous().data<float>(),
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov2D_precomp.contiguous().data<float>(),
		prefiltered,
		out_intensity.contiguous().data<float>(),
		radii.contiguous().data<int>(),
		debug);
  }
  return std::make_tuple(rendered, out_intensity, radii, geomBuffer, binningBuffer, imgBuffer);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
	const torch::Tensor& means2D,
	const torch::Tensor& radii,
    const torch::Tensor& intensity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov2D_precomp,
    const torch::Tensor& dL_dout_intensity,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const bool debug)
{
  cudaSetDevice(means2D.device().index());

  const int P = means2D.size(0);
  const int C = dL_dout_intensity.size(0);
  const int H = dL_dout_intensity.size(1);
  const int W = dL_dout_intensity.size(2);

  torch::Tensor dL_dmeans2D = torch::zeros({P, 2}, means2D.options());
  torch::Tensor dL_dintensity= torch::zeros({P, C}, means2D.options());
  torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means2D.options());
  torch::Tensor dL_dcov2D = torch::zeros({P, 3}, means2D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 2}, means2D.options());
  torch::Tensor dL_drotations = torch::zeros({P}, means2D.options());

  if(P != 0)
  {
	  CudaRasterizer::Rasterizer::backward(P, R,
	  C, W, H,
	  intensity.contiguous().data<float>(),
	  scales.data_ptr<float>(),
	  scale_modifier,
	  rotations.data_ptr<float>(),
	  cov2D_precomp.contiguous().data<float>(),
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  dL_dout_intensity.contiguous().data<float>(),
	  dL_dmeans2D.contiguous().data<float>(),
	  dL_dconic.contiguous().data<float>(),
	  dL_dintensity.contiguous().data<float>(),
	  dL_dcov2D.contiguous().data<float>(),
	  dL_dscales.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  debug);
  }

  return std::make_tuple(dL_dmeans2D, dL_dintensity, torch::Tensor(), dL_dcov2D, dL_dscales, dL_drotations);
}

std::tuple<torch::Tensor, torch::Tensor>
 markVisible(
		torch::Tensor& means2D,
		const int H, const int W)
{
  cudaSetDevice(means2D.device().index());
  const int P = means2D.size(0);

  torch::Tensor present = torch::full({P}, false, means2D.options().dtype(at::kBool));
  torch::Tensor proj_points = torch::zeros({P, 2}, means2D.options());

  if(P != 0)
  {
	CudaRasterizer::Rasterizer::markVisible(P,
		means2D.contiguous().data<float>(),
		H, W,
		present.contiguous().data<bool>(),
		proj_points.contiguous().data<float>());
  }

  return std::make_tuple(present, proj_points);
}
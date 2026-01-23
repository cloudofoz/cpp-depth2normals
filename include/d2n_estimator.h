/* ***********************************************************
 *
 * Description:
 *  d2n_estimator.h/cpp estimates surface normals from a depth map using
 *  classical image processing (no ML).
 *
 * Procedure (3 steps):
 *  1) Depth -> XYZ (range image) + valid mask   [pinhole back-projection]
 *  2) XYZ   -> dU, dV (tangent vectors)        [derivative filters]
 *  3) dU,dV -> normals                         [cross product + normalize]
 *
 * Notes:
 *  - Dataset convention: Z == 1.0 denotes background (invalid).
 *  - A "safe" mask is built (erosion) so derivatives are not computed across
 *    valid/invalid boundaries.
 *
 * ----------------------------------------------------------
 *
 *  Copyright (C) 2026 Claudio Z. (cloudofoz)
 *
 *  Permission is hereby granted, free of charge, to any person obtaining a copy
 *  of this software and associated documentation files (the "Software"), to deal
 *  in the Software without restriction, including without limitation the rights
 *  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *  copies of the Software, and to permit persons to whom the Software is
 *  furnished to do so, subject to the following conditions:
 *
 *  The above copyright notice and this permission notice shall be included in all
 *  copies or substantial portions of the Software.
 *
 *  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *  SOFTWARE.
 *
 * **********************************************************/

#pragma once

#include "d2n_dataset.h"

 //---------------------------------------------------------
 // Estimator parameters

struct D2NEstimatorParams
{
    // Derivative operator used to estimate the local tangents (dU, dV).
    // - Sobel:  odd kernel size (1,3,5,7,...); noise for smoothing as ksize grows
	// - Scharr: fixed 3x3; sharper and more directionally consistent than Sobel(3)
	// - Prewitt: fixed 3x3; simple reference operator, minimal smoothing
    enum class DerivativeFilter : std::uint8_t
    {
        Sobel = 0,
        Scharr,
        Prewitt
    };

    DerivativeFilter filter = DerivativeFilter::Sobel;

    // Kernel size for Sobel (odd). For Scharr/Prewitt this must be 3.
    int ksize = 3;

    // Erosion iterations applied to valid_mask to build a "safe" mask.
    // This prevents computing derivatives across valid/invalid boundaries.
    // -1 = auto (use the filter support radius).
    int maskErodeIters = -1;
};

//---------------------------------------------------------
// Estimator output

struct D2NEstimatorOutput
{
    // 3D point map (CV_32FC3): each pixel contains (X,Y,Z) in camera space.
    cv::Mat xyz;

    // Tangent vectors (CV_32FC3):
    // du = dP/du (horizontal derivative), dv = dP/dv (vertical derivative).
    cv::Mat du, dv;

    // Estimated normals (CV_32FC3), components in [-1, 1].
    cv::Mat estimated_normals;

    // Validity mask (CV_8UC1): 0 = invalid, 255 = valid.
    cv::Mat valid_mask;

    // Number of valid pixels
    int valid_pixels = 0;
};

//---------------------------------------------------------

// High-level normal estimation function
//
// This function connects all the individual steps
// of the depth-to-normals pipeline.
//
// Data Flow:
//
//   depth image
//        -> 3D point map (XYZ)
//        -> spatial derivatives (dU, dV)
//        -> surface normals
//
// Each step operates on the output of the previous one.
bool d2n_estimate(const Dataset& ds,
    const DatasetFrame& inFrame,
    const D2NEstimatorParams& params,
    D2NEstimatorOutput& outResult);

/* ***********************************************************
 *
 * Description:
 *  d2n_evaluator.h/cpp computes evaluation metrics between an estimated
 *  normal map and the ground truth normal map.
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

#include <opencv2/opencv.hpp>
#include "d2n_estimator.h"

//---------------------------------------------------------

// Metrics for a single frame (angular error between estimated normals and GT).
struct D2NEvaluatorMetrics
{
	// Angular errors (degrees), computed over valid pixels only.
	double mae_deg = 0.0; // mean angular error
	double median_deg = 0.0; // median angular error
	double std_deg = 0.0; // standard deviation of angular error

	// Percent of valid pixels below an angular error threshold (degrees).
	double pct_below_5deg = 0.0;
	double pct_below_10deg = 0.0;
	double pct_below_20deg = 0.0;

	// Min / Max error angle (used for debugging)
	double min_deg = 0.0;
	double max_deg = 0.0;
};

//---------------------------------------------------------

struct D2NEvaluatorParams
{
	// Normalize inputs before comparison (robustness).
	bool normalize_gt = true;
	bool normalize_estimated = true;

	// If true: n and -n considered equivalent.
	bool use_unsigned_angle = true;

	// If true, writes a per-pixel angular error heatmap in degrees (used in the UI interface)
	bool output_error_heatmap = false;
};

//---------------------------------------------------------

// Evaluates estimated normals against ground truth normals.
//
// - For each valid pixel, it compares the estimated normal with the GT normal.
// - The comparison is the angular distance (in degrees) between the two vectors.
// - It then aggregates those per-pixel errors into summary metrics (mean, median, std, thresholds).
//
// Note:
// - Only pixels where est.valid_mask != 0 are considered.
// - Optionally, normals can be normalized here.
// - Optionally, the angle can be "unsigned" (n and -n as equivalent).
// - Optionally, a per-pixel heatmap of angular error can be produced.
D2NEvaluatorMetrics d2n_evaluate(const D2NEstimatorOutput& est,
                                 const cv::Mat& gt_normals,
                                 const D2NEvaluatorParams& opt,
                                 cv::Mat* outAngleErrorHeatmap = nullptr);

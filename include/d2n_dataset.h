/* ***********************************************************
 *
 * Description:
 *  d2n_dataset.h/cpp handles I/O for a ZIP-based dataset.
 *
 *  Each dataset ZIP contains:
 *   1) params.txt          : camera intrinsics and frame count
 *   2) depth/*.bin         : raw float32 depth maps
 *   3) normal/*.png        : 16-bit RGB ground-truth normals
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

#include <miniz.h>
#include <string>
#include <opencv2/core/mat.hpp>

//---------------------------------------------------------
// Camera and dataset structures

// Pinhole camera intrinsics (pixel coordinates).
struct CameraIntrinsics
{
    float fx; // focal length along x (pixels)
    float fy; // focal length along y (pixels)
    float cx; // principal point x (pixels)
    float cy; // principal point y (pixels)
};

// Dataset-level parameters parsed from params.txt.
struct DatasetParams
{
    // Camera intrinsics used for depth back-projection.
    CameraIntrinsics K;

    // Number of frames available in the dataset.
    int num_frames = 0;
};

// Handle to a single dataset (one scene / zip archive).
struct Dataset
{
    // Zip archive containing depth and normal data.
    mz_zip_archive zip_file{};

    // Dataset parameters (camera intrinsics, frame count).
    DatasetParams params{};

    // Scene name (derived from the zip filename).
    std::string name;

    // True if the zip archive has been successfully opened.
    bool is_opened = false;
};

// Per-frame data loaded from the dataset.
struct DatasetFrame
{
    // Depth map (CV_32FC1).
    cv::Mat depth;

    // Ground-truth normals (CV_32FC3), components in [-1, 1].
    cv::Mat ground_truth_normals;
};

//---------------------------------------------------------
// Dataset API

// Opens a dataset zip archive and parses its parameters.
bool dataset_open(const char* zipPath, Dataset& dataset);

// Closes the dataset and releases associated resources.
void dataset_close(Dataset& dataset);

// Loads a single frame (depth + ground-truth normals).
bool dataset_read_frame(const Dataset& ds,
    int frameIndex,
    DatasetFrame& outFrame);

/* ***********************************************************
 *
 * Description:
 *  d2n_ui.h/cpp implements a minimal interactive UI (when the CLI is not used).
 *  The UI visualizes a per-pixel angular error heatmap for a single frame,
 *  using a color-mapped shader to represent errors from minimum to maximum.
 *
 *  It also provides basic controls to switch dataset/frame and parameters.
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

#include <raylib.h>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "d2n_dataset.h"
#include "d2n_estimator.h"
#include "d2n_evaluator.h"

 // Default UI font size (pixels).
#define FONT_SIZE 24

//---------------------------------------------------------
// UI state container

struct UIContext
{
    // UI resources
    Font font{};

    // Available dataset ZIP filenames (e.g., from assets/datasets).
    std::vector<std::string> datasets_filepaths;

    // Current dataset/frame and processing configuration.
    Dataset dataset{};                     // ZIP data file
    DatasetFrame frame{};                  // data of a specific frame loaded in memory from the dataset
    D2NEstimatorParams est_params{};       // normal estimation parameters (e.g. which derivative filter)
    D2NEstimatorOutput est_output{};       // computed data (e.g. the estimated normals)
    D2NEvaluatorParams eval_params{};      // evaluation options (e.g., heatmap output)
    D2NEvaluatorMetrics eval_metrics{};    // computed metrics for the current frame

    // Rendering resources
    RenderTexture rt{};        // optional off-screen rendering
    Shader heatmap_shader{};   // maps scalar error values -> colors

    Texture2D depth_tex{};     // visualization of depth
    Texture2D gt_tex{};        // visualization of GT normals
    Texture2D est_tex{};       // visualization of estimated normals
    Texture2D main_tex{};      // visualization of angular error heatmap

    // Heatmap data in CPU memory (CV_32FC1, degrees).
    cv::Mat heatmap;

    // Current selection
    int current_dataset_idx = 0;
    int current_frame = 1; // dataset frame's names are 1-based in this project

    // If true shows the valid pixel mask instead of the heatmap
    bool show_mask = false;
};

//---------------------------------------------------------
// UI API

// Initializes UI resources (fonts, shaders, textures) and loads initial dataset/frame.
bool ui_init(UIContext& guiCtx);

// Draws a frame of the UI and handles user input.
bool ui_draw(UIContext& guiCtx);

// Frees UI resources (textures, shaders, render targets) and closes dataset if needed.
void ui_free(UIContext& guiCtx);

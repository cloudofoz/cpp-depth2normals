/* ***********************************************************
 *
 * Description:
 *  d2n_cli.h/cpp implements the command-line interface (CLI)
 *  for running the depth-to-normals pipeline on one or more datasets.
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

#include "d2n_cli.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include <raylib.h>

#include "d2n_estimator.h"
#include "d2n_evaluator.h"

 //---------------------------------------------------------
 // CLI help

static void print_instructions()
{
    std::cout <<
        "\nDepth to Normals: Command-line interface\n"
        "\n"
        "Supported options:\n"
		"  -h                              : shows CLI instructions\n"
        "  -dataset <file>.zip             : input dataset\n"
        "  -dataset                        : process all datasets in assets/datasets\n"
        "  -filter  <sobel|prewitt|scharr> : derivative filter (default: sobel)\n"
        "\n"
        "Output:\n"
        "  Results are written to: results/<dataset>_results_<filter>.txt\n"
        "\n"
        "Note:\n"
        "  Other parameters (e.g., kernel size, mask erosion) use default values\n"
        "  to keep the CLI simple and focused.\n\n";
}

static std::string get_filter_name(const D2NEstimatorParams::DerivativeFilter filter)
{
    switch (filter)
    {
    case D2NEstimatorParams::DerivativeFilter::Sobel:   return "sobel";
    case D2NEstimatorParams::DerivativeFilter::Prewitt: return "prewitt";
    case D2NEstimatorParams::DerivativeFilter::Scharr:  return "scharr";
    default:                                            return "unknown";
    }
}

//---------------------------------------------------------
// Results output

static void write_metrics(const std::string& result_filename,
    const std::string& dataset_name,
    std::size_t frames,
    const D2NEvaluatorMetrics& m,
    D2NEstimatorParams::DerivativeFilter derivative_filter)
{
    std::ofstream out(result_filename);
    if (!out.is_open())
    {
        TraceLog(LOG_ERROR, "Cannot write results file: '%s'", result_filename.c_str());
        return;
    }

    out << std::fixed << std::setprecision(4);

    out << "Dataset: " << dataset_name << "\n";
    out << "Frames: " << frames << "\n";
    out << "Filter: " << get_filter_name(derivative_filter) << "\n\n";

    out << "Angular error (degrees)\n";
    out << "  MAE:     " << m.mae_deg << "\n";
    out << "  Median:  " << m.median_deg << "\n";
    out << "  StdDev:  " << m.std_deg << "\n\n";

    out << "Percentage below threshold\n";
    out << "  < 5 deg:  " << m.pct_below_5deg << " %\n";
    out << "  <10 deg:  " << m.pct_below_10deg << " %\n";
    out << "  <20 deg:  " << m.pct_below_20deg << " %\n";
}

//---------------------------------------------------------
// Dataset evaluation

static bool evaluate_dataset(const char* dataset_path, const D2NEstimatorParams& params)
{
    TraceLog(LOG_INFO, "Opening dataset: '%s'", dataset_path);
    TraceLog(LOG_INFO, "Derivative filter: %s", get_filter_name(params.filter).c_str());

    Dataset dataset;
    DatasetFrame frame;
    D2NEstimatorOutput estimation;

    if (!dataset_open(dataset_path, dataset))
        return false;

    // Aggregate metrics across frames (simple per-frame averaging for the CLI).
    D2NEvaluatorMetrics agg{};
    int processedFrames = 0;

    D2NEvaluatorParams evaluation_options{}; // default (no heatmap for CLI)

    for (int i = 1; i <= dataset.params.num_frames; ++i)
    {
        TraceLog(LOG_INFO, "Processing frame %d / %d", i, dataset.params.num_frames);

        if (!dataset_read_frame(dataset, i, frame))
        {
            TraceLog(LOG_WARNING, "Cannot read frame %d", i);
            continue;
        }

        if (!d2n_estimate(dataset, frame, params, estimation))
        {
            TraceLog(LOG_WARNING, "Cannot estimate normals for frame %d", i);
            continue;
        }

        const D2NEvaluatorMetrics m =
            d2n_evaluate(estimation, frame.ground_truth_normals, evaluation_options);

        agg.mae_deg += m.mae_deg;
        agg.median_deg += m.median_deg;
        agg.std_deg += m.std_deg;
        agg.pct_below_5deg += m.pct_below_5deg;
        agg.pct_below_10deg += m.pct_below_10deg;
        agg.pct_below_20deg += m.pct_below_20deg;

        ++processedFrames;
    }

    if (processedFrames == 0)
    {
        TraceLog(LOG_ERROR, "No frames processed for '%s'", dataset_path);
        dataset_close(dataset);
        return false;
    }

    // Average over processed frames (frames may be skipped if reading/estimation fails).
    agg.mae_deg /= processedFrames;
    agg.median_deg /= processedFrames;
    agg.std_deg /= processedFrames;
    agg.pct_below_5deg /= processedFrames;
    agg.pct_below_10deg /= processedFrames;
    agg.pct_below_20deg /= processedFrames;

    const char* result_filename = TextFormat("results/%s_results_%s.txt",
        GetFileNameWithoutExt(dataset_path),
        get_filter_name(params.filter).c_str());

    if (!DirectoryExists("./results"))
    {
        MakeDirectory("./results");
    }

    write_metrics(result_filename, dataset.name, static_cast<std::size_t>(processedFrames), agg, params.filter);

    dataset_close(dataset);

    TraceLog(LOG_INFO, "Done. Results: %s\n", result_filename);
    return true;
}

//---------------------------------------------------------
// CLI entry point

bool d2n_cli(int argc, char** argv)
{
    if (argc < 2)
    {
        print_instructions();
        return false;
    }

    // Ensure output folder exists.
    if (!DirectoryExists("./results"))
    {
        if (0 != MakeDirectory("./results"))
        {
            TraceLog(LOG_ERROR, "Cannot create the 'results' subfolder.");
            return false;
        }
    }

    std::vector<std::string> dataset_names;
    D2NEstimatorParams estimator_params; // defaults (filter = sobel)

    bool process_all_datasets = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string param = argv[i];

        if (param == "-h")
        {
            print_instructions();
            return true;
        }
        else if (param == "-dataset")
        {
            // Shorthand: "-dataset" (no value) means "process all datasets".
            if (i + 1 >= argc)
            {
                process_all_datasets = true;
                continue;
            }

            // Look at the next token without consuming it yet.
            const char* next = argv[i + 1];

            // If next is another option (starts with '-'), treat as "process all".
            if (next[0] == '-')
            {
                process_all_datasets = true;
                continue;
            }

            // Consume the value.
            const std::string value = argv[++i];

            dataset_names.emplace_back(value);
        }
        else if (param == "-filter")
        {
            if (i + 1 >= argc || argv[i + 1][0] == '-')
            {
                print_instructions();
                return false;
            }

            const std::string value = argv[++i];

            if (value == "prewitt")
                estimator_params.filter = D2NEstimatorParams::DerivativeFilter::Prewitt;
            else if (value == "scharr")
                estimator_params.filter = D2NEstimatorParams::DerivativeFilter::Scharr;
            else if (value == "sobel")
                estimator_params.filter = D2NEstimatorParams::DerivativeFilter::Sobel;
            else
            {
                TraceLog(LOG_WARNING, "Unknown filter '%s'. Using default: sobel.", value.c_str());
                estimator_params.filter = D2NEstimatorParams::DerivativeFilter::Sobel;
            }
        }
        else
        {
            TraceLog(LOG_WARNING, "Unknown option '%s'", param.c_str());
            print_instructions();
            return false;
        }
    }

    if (process_all_datasets || dataset_names.empty())
    {
        dataset_names = get_datasets_file_paths();
    }

    for (const auto& filename : dataset_names)
    {
        if (!evaluate_dataset(filename.c_str(), estimator_params))
            TraceLog(LOG_ERROR, "Error while evaluating '%s'", filename.c_str());
    }

    return true;
}

std::vector<std::string> get_datasets_file_paths()
{
    std::vector<std::string> dataset_names;

    const std::string folder = "assets/datasets";

    if (!std::filesystem::exists(folder))
    {
        TraceLog(LOG_ERROR, "Datasets folder not found: '%s'", folder.c_str());
        return {};
    }

    for (const auto& entry : std::filesystem::directory_iterator(folder))
    {
        if (!entry.is_regular_file())
            continue;

        dataset_names.emplace_back(entry.path().string());
    }

    return std::move(dataset_names);
}

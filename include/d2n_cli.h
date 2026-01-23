/* ***********************************************************
 *
 * Description:
 *  d2n_cli.h/cpp implements the command-line interface (CLI)
 *  for running the depth-to-normals pipeline on a dataset.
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
#include <string>
#include <vector>

//--------------------------------------------------------
// Helper functions

// Retrieves a list of the available datasets
std::vector<std::string> get_datasets_file_paths();

//--------------------------------------------------------

// Command-line interface entry point.
 //
 // Supported options:
 //  -h								 : shows CLI instructions
 //  -dataset <file>.zip             : input dataset (can be repeated)
 //  -dataset                        : process all datasets in assets/datasets
 //  -filter  <sobel|prewitt|scharr> : derivative filter (default: sobel)
 //
 // Output:
 //  Results are written to "results/<dataset>_results_<filter>.txt".
 //
 // Note:
 //  Other parameters (e.g., kernel size, mask erosion) are kept to
 //  default values to keep the CLI simple and focused.
bool d2n_cli(int argc, char** argv);



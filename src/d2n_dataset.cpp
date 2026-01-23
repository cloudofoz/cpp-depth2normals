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

#include "d2n_dataset.h"

#include <raylib.h>
#include <sstream>
#include <vector>
#include <cstdint>
#include <cmath>

#include "opencv2/opencv.hpp"

using DataBuffer = std::vector<uint8_t>;

//---------------------------------------------------------
// Internal helpers (zip I/O)

static std::string dataset_make_fullpath(const Dataset& ds, const char* filePath)
{
    // Files inside the zip are stored as: "<scene_name>/<relative_path>"
    // Accept both "depth/..." and "/depth/...".
    const char* rel = (filePath && filePath[0] == '/') ? (filePath + 1) : filePath;
    return ds.name + "/" + rel;
}

// Locates a file inside the dataset archive and returns its index and size (bytes).
static bool dataset_find_file(const Dataset& ds,
    const char* filePath,
    int& outFileIndex,
    uint64_t& outFileSize)
{
    const std::string fullPath = dataset_make_fullpath(ds, filePath);

    // miniz API is not const-correct: it requires non-const archive pointer.
    outFileIndex = mz_zip_reader_locate_file(
        const_cast<mz_zip_archive*>(&ds.zip_file),
        fullPath.c_str(),
        nullptr,
        0);

    if (outFileIndex < 0)
    {
        TraceLog(LOG_ERROR, "Cannot find '%s' in '%s.zip'", fullPath.c_str(), ds.name.c_str());
        return false;
    }

    mz_zip_archive_file_stat st{};
    if (!mz_zip_reader_file_stat(
        const_cast<mz_zip_archive*>(&ds.zip_file),
        outFileIndex,
        &st))
    {
        TraceLog(LOG_ERROR, "Cannot stat '%s' in '%s.zip'", fullPath.c_str(), ds.name.c_str());
        return false;
    }

    outFileSize = st.m_uncomp_size;

    if (outFileSize == 0)
    {
        TraceLog(LOG_ERROR, "Empty file '%s' in '%s.zip'", fullPath.c_str(), ds.name.c_str());
        return false;
    }

    return true;
}

// Extracts a file from the dataset ZIP into a pre-allocated memory buffer.
static bool dataset_extract_file(const Dataset& ds,
    int fileIndex,
    void* outBuffer,
    uint64_t outBufferSize)
{
    if (!mz_zip_reader_extract_to_mem(
        const_cast<mz_zip_archive*>(&ds.zip_file),
        fileIndex,
        outBuffer,
        outBufferSize,
        0))
    {
        TraceLog(LOG_ERROR, "Cannot extract file #%i from '%s.zip' to memory.", fileIndex, ds.name.c_str());
        return false;
    }
    return true;
}

//---------------------------------------------------------
// Public API

void dataset_close(Dataset& dataset)
{
    if (dataset.is_opened)
    {
        mz_zip_reader_end(&dataset.zip_file);
        dataset = {};
    }
}

// Reads an arbitrary file from the dataset zip into a byte buffer (uncompressed content).
bool dataset_read_file(const Dataset& ds, const char* filePath, DataBuffer& out)
{
    out.clear();

    if (!ds.is_opened)
    {
        TraceLog(LOG_ERROR, "Dataset must be opened before reading.");
        return false;
    }

    int fileIndex = -1;
    uint64_t fileSize = 0;

    if (!dataset_find_file(ds, filePath, fileIndex, fileSize))
        return false;

    out.resize(static_cast<size_t>(fileSize));

    if (!dataset_extract_file(ds, fileIndex, out.data(), fileSize))
    {
        out.clear();
        return false;
    }

    return true;
}

// Reads a text file from the dataset zip into a std::string.
bool dataset_read_text(const Dataset& ds, const char* filePath, std::string& out)
{
    DataBuffer buf;
    if (!dataset_read_file(ds, filePath, buf))
        return false;

    out.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
    return true;
}

//---------------------------------------------------------
// Frame loaders

// Loads ground-truth normals:
// - PNG 16-bit RGB (decoded by OpenCV as BGR)
// - converted to CV_32FC3 in [-1, 1]
// - optional per-pixel normalization for robustness
static bool dataset_load_normal_gt(const Dataset& ds, int frameIndex, cv::Mat& outNormals)
{
    const std::string relPath = TextFormat("normal/%06d.png", frameIndex);

    int fileIndex = -1;
    uint64_t fileSize = 0;
    if (!dataset_find_file(ds, relPath.c_str(), fileIndex, fileSize))
        return false;

    // Load compressed PNG bytes into a 1D Mat buffer.
    cv::Mat raw(1, static_cast<int>(fileSize), CV_8UC1);
    if (!dataset_extract_file(ds, fileIndex, raw.data, fileSize))
        return false;

    // Decode PNG from memory.
    cv::Mat img = cv::imdecode(raw, cv::IMREAD_UNCHANGED);
    if (img.empty())
    {
        TraceLog(LOG_ERROR, "Failed to decode GT normal PNG for frame %d.", frameIndex);
        return false;
    }

    // Expected: 16-bit, 3-channel image.
    if (img.type() != CV_16UC3)
        TraceLog(LOG_WARNING, "GT normal unexpected type: %d (expected CV_16UC3).", img.type());

    // OpenCV decodes as BGR by default; dataset is assumed to be RGB.
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);

    // Map [0, 65535] -> [-1, 1] per channel.
    // Using convertTo avoids MatExpr warnings and is numerically stable.
    img.convertTo(outNormals, CV_32FC3, 2.0 / 65535.0, -1.0);

    // Normalize per-pixel (for robustness).
    for (int y = 0; y < outNormals.rows; ++y)
    {
        cv::Vec3f* row = outNormals.ptr<cv::Vec3f>(y);
        for (int x = 0; x < outNormals.cols; ++x)
        {
            const cv::Vec3f n = row[x];
            const float len = std::sqrt(n.dot(n));
            if (len > FLT_EPSILON)
                row[x] = n / len;
        }
    }

    return true;
}

// Loads depth:
// - raw float32 binary (width*height floats)
// - returned as CV_32FC1
static bool dataset_load_depth(const Dataset& ds,
    int frameIndex,
    int width,
    int height,
    cv::Mat& outDepth)
{
    outDepth.release();

    if (!ds.is_opened)
    {
        TraceLog(LOG_ERROR, "Dataset must be opened before reading.");
        return false;
    }

    const std::string relPath = TextFormat("depth/%06d.bin", frameIndex);

    int fileIndex = -1;
    uint64_t fileSize = 0;
    if (!dataset_find_file(ds, relPath.c_str(), fileIndex, fileSize))
        return false;

    const uint64_t expected = static_cast<uint64_t>(width) *
        static_cast<uint64_t>(height) *
        sizeof(float);

    if (fileSize != expected)
    {
        TraceLog(LOG_ERROR,
            "Depth '%s' in '%s.zip' has wrong size (%llu bytes). Expected %ix%ix%u (%llu bytes).",
            relPath.c_str(), ds.name.c_str(),
            fileSize,
            width, height, static_cast<unsigned>(sizeof(float)),
            expected);
        return false;
    }

    // Allocate the destination Mat and extract directly into its data buffer.
    outDepth = cv::Mat(height, width, CV_32FC1);

    if (!dataset_extract_file(ds, fileIndex, outDepth.data, expected))
    {
        outDepth.release();
        return false;
    }

    return true;
}

// Loads a single frame: GT normals first (to get width/height), then depth.
bool dataset_read_frame(const Dataset& ds, int frameIndex, DatasetFrame& outFrame)
{
    if (!dataset_load_normal_gt(ds, frameIndex, outFrame.ground_truth_normals))
        return false;

    return dataset_load_depth(ds,
        frameIndex,
        outFrame.ground_truth_normals.cols,
        outFrame.ground_truth_normals.rows,
        outFrame.depth);
}

//---------------------------------------------------------
// Params

static bool dataset_load_params(Dataset& ds)
{
    std::string txt;
    if (!dataset_read_text(ds, "params.txt", txt))
        return false;

    // Format: fx fy cx cy N
    std::istringstream iss(txt);
    iss >> ds.params.K.fx
        >> ds.params.K.fy
        >> ds.params.K.cx
        >> ds.params.K.cy
        >> ds.params.num_frames;

    // Dataset convention: cx,cy appear to be 1-based -> convert to 0-based.
    ds.params.K.cx -= 1.0f;
    ds.params.K.cy -= 1.0f;

    return !iss.fail();
}

bool dataset_open(const char* zipPath, Dataset& dataset)
{
    dataset_close(dataset);

    if (!mz_zip_reader_init_file(&dataset.zip_file, zipPath, 0))
    {
        TraceLog(LOG_ERROR, "Failed to open zip '%s'", zipPath);
        return false;
    }

    dataset.name = GetFileNameWithoutExt(zipPath);
    dataset.is_opened = true;

    if (!dataset_load_params(dataset))
    {
        TraceLog(LOG_ERROR, "Failed to read dataset parameters from '%s'", zipPath);
        dataset_close(dataset);
        return false;
    }

    return true;
}

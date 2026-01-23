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

#include "d2n_ui.h"
#include "d2n_cli.h"
#include "d2n_dataset.h"

#define RAYGUI_IMPLEMENTATION
#include "raygui.h"
#include "style_ashes.h"

//----------------------------------------------------------------------

constexpr float kSecondaryViewportScale = 0.5f;

//----------------------------------------------------------------------
// Small helper for integer positioning

struct Point
{
	int x, y;

	Point operator +(const Point& p) const
	{
		return Point{x + p.x, y + p.y};
	}
};

//----------------------------------------------------------------------
// OpenCV Mat -> raylib texture upload

bool ui_mat_to_texture(const cv::Mat& input, Texture2D& output)
{
	if (input.empty())
		return false;

	const int w = input.cols;
	const int h = input.rows;

	// Staging buffers reused across calls (viewer is single-thread).
	static cv::Mat rgba8; // CV_8UC4
	static cv::Mat u8; // CV_8UC1 or CV_8UC3 depending on branch
	static cv::Mat tmp01; // CV_32FC3

	// (Re)create texture if needed.
	const bool needCreate =
		(output.id == 0) ||
		(output.width != w) ||
		(output.height != h) ||
		(output.format != PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);

	if (needCreate)
	{
		if (output.id != 0)
			UnloadTexture(output);

		// Prepare a valid initial RGBA buffer for the GPU texture.
		rgba8.create(h, w, CV_8UC4);
		rgba8.setTo(cv::Scalar(0, 0, 0, 255));

		Image img{};
		img.data = rgba8.data;
		img.width = w;
		img.height = h;
		img.mipmaps = 1;
		img.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;

		output = LoadTextureFromImage(img);
		if (output.id == 0)
			return false;

		SetTextureFilter(output, TEXTURE_FILTER_BILINEAR);
	}

	rgba8.create(h, w, CV_8UC4);

	switch (input.type())
	{
	case CV_8UC1:
		{
			// GRAY -> RGBA
			cv::cvtColor(input, rgba8, cv::COLOR_GRAY2RGBA);
		}
		break;

	case CV_8UC3:
		{
			// BGR -> RGBA
			cv::cvtColor(input, rgba8, cv::COLOR_BGR2RGBA);
		}
		break;

	case CV_8UC4:
		{
			// BGRA -> RGBA
			cv::cvtColor(input, rgba8, cv::COLOR_BGRA2RGBA);
		}
		break;

	case CV_16UC1:
		{
			// Normalize scalar field to 8-bit, then GRAY -> RGBA
			u8.create(h, w, CV_8UC1);
			cv::normalize(input, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
			cv::cvtColor(u8, rgba8, cv::COLOR_GRAY2RGBA);
		}
		break;

	case CV_16UC3:
		{
			// 16-bit RGB/BGR image: downscale to 8-bit, then -> RGBA
			u8.create(h, w, CV_8UC3);
			input.convertTo(u8, CV_8UC3, 1.0 / 256.0);
			cv::cvtColor(u8, rgba8, cv::COLOR_BGR2RGBA);
		}
		break;

	case CV_32FC1:
		{
			// Normalize float scalar to 8-bit, then GRAY -> RGBA
			u8.create(h, w, CV_8UC1);
			cv::normalize(input, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
			cv::cvtColor(u8, rgba8, cv::COLOR_GRAY2RGBA);
		}
		break;

	case CV_32FC3:
		{
			// Debug normals/xyz: [-1,1] -> [0,1] -> [0,255]
			tmp01.create(h, w, CV_32FC3);
			u8.create(h, w, CV_8UC3);

			input.convertTo(tmp01, CV_32FC3, 0.5, 0.5); // [-1,1] -> [0,1]
			tmp01.convertTo(u8, CV_8UC3, 255.0); // [0,1] -> [0,255]

			// Assume channels are logically RGB (x,y,z) -> (R,G,B)
			cv::cvtColor(u8, rgba8, cv::COLOR_RGB2RGBA);
		}
		break;

	default:
		return false;
	}

	UpdateTexture(output, rgba8.data);
	return true;
}

//----------------------------------------------------------------------
// Texture drawing helpers

void ui_draw_texture(const Texture2D& t, const int x, const int y, const float scale, const bool flip)
{
	const float fw = static_cast<float>(t.width);
	const float fh = static_cast<float>(t.height);
	const float fx = static_cast<float>(x);
	const float fy = static_cast<float>(y);

	Rectangle src = flip ? Rectangle{fw, 0.0f, fw, -fh} : Rectangle{0.0f, 0.0f, fw, fh};

	auto dst = Rectangle{
		fx, fy,
		fw * scale,
		fh * scale
	};

	DrawTexturePro(t, src, dst, {0.0f, 0.0f}, 0.0f, WHITE);
}

void ui_draw_texture_fit(const Texture2D& tex, bool flip = true)
{
	const float screenW = static_cast<float>(GetScreenWidth());
	const float screenH = static_cast<float>(GetScreenHeight());

	const float texW = static_cast<float>(tex.width);
	const float texH = static_cast<float>(tex.height);

	const float scale = fminf(screenW / texW, screenH / texH);

	const float destW = texW * scale;
	const float destH = texH * scale;

	Rectangle source = flip ? Rectangle{0.0f, 0.0f, texW, -texH} : Rectangle{0.0f, 0.0f, texW, texH};

	Rectangle dest = {
		(screenW - destW) * 0.5f,
		(screenH - destH) * 0.5f,
		destW,
		destH
	};

	DrawTexturePro(tex, source, dest, {0.0f, 0.0f}, 0.0f, WHITE);
}

static void draw_viewport_title(float x, float y, float w, float h, const char* title)
{
	constexpr float kTitleH = 24.0f;
	constexpr float kPadX = 5.0f;
	constexpr float kBottomPx = 30.0f; // distance from bottom of the viewport

	constexpr float kBgAlpha = 0.8f;

	// Title bar anchored to the bottom of the viewport
	const float barY = y + h - kBottomPx;

	DrawRectangle(static_cast<int>(x), static_cast<int>(barY), static_cast<int>(w), static_cast<int>(kTitleH),
	              Fade(BLACK, kBgAlpha));
	GuiLabel({x + kPadX, barY, w, kTitleH}, title);
}

//----------------------------------------------------------------------
// Mouse coordinate mapping for RT UI

void begin_gui(UIContext& c)
{
	const float screenW = static_cast<float>(GetScreenWidth());
	const float screenH = static_cast<float>(GetScreenHeight());

	const float texW = static_cast<float>(c.rt.texture.width);
	const float texH = static_cast<float>(c.rt.texture.height);

	// Scale used to draw the RenderTexture while preserving aspect ratio.
	const float drawScale = fminf(screenW / texW, screenH / texH);

	const float destW = texW * drawScale;
	const float destH = texH * drawScale;

	Rectangle destRect = {
		(screenW - destW) * 0.5f,
		(screenH - destH) * 0.5f,
		destW,
		destH
	};

	// Mouse mapping (screen -> RT coordinates).
	const float mouseScale = 1.0f / drawScale;

	Vector2 offset = {
		-destRect.x * mouseScale,
		-destRect.y * mouseScale
	};

	SetMouseScale(mouseScale, mouseScale);
	SetMouseOffset(static_cast<int>(offset.x), static_cast<int>(offset.y));
}

void end_gui()
{
	SetMouseScale(1.0f, 1.0f);
	SetMouseOffset(0, 0);
}

//----------------------------------------------------------------------

// Frame processing
bool process_frame(UIContext& ctx)
{
	// Validate dataset index early to avoid out-of-bounds access.
	if (ctx.current_dataset_idx < 0 ||
		ctx.current_dataset_idx >= static_cast<int>(ctx.datasets_filepaths.size()))
	{
		TraceLog(LOG_ERROR, "Invalid dataset index");
		return false;
	}

	const std::string& dataset_path = ctx.datasets_filepaths[ctx.current_dataset_idx];

	// Open the dataset only if it is different from the one currently loaded.
	// Compare using the file name without extension.
	const std::string requested_name = GetFileNameWithoutExt(dataset_path.c_str());
	const bool need_open = (requested_name != ctx.dataset.name);

	if (need_open)
	{
		if (!dataset_open(dataset_path.c_str(), ctx.dataset))
			return false;
	}

	// Load input frame (depth + ground truth normals, ...).
	if (!dataset_read_frame(ctx.dataset, ctx.current_frame, ctx.frame))
		return false;

	// Run the estimation pipeline.
	if (!d2n_estimate(ctx.dataset, ctx.frame, ctx.est_params, ctx.est_output))
		return false;

	// Evaluate the result (and fill the heatmap).
	ctx.eval_metrics = d2n_evaluate(ctx.est_output,
		ctx.frame.ground_truth_normals,
		ctx.eval_params,
		&ctx.heatmap);

	// Upload textures used in the window.
	ui_mat_to_texture(ctx.frame.depth, ctx.depth_tex);
	ui_mat_to_texture(ctx.frame.ground_truth_normals, ctx.gt_tex);
	ui_mat_to_texture(ctx.est_output.estimated_normals, ctx.est_tex);

	if (ctx.show_mask)
		ui_mat_to_texture(ctx.est_output.valid_mask, ctx.main_tex);
	else
		ui_mat_to_texture(ctx.heatmap, ctx.main_tex);

	return true;
}


//----------------------------------------------------------------------

bool ui_init(UIContext& guiCtx)
{
	ui_free(guiCtx);

	guiCtx.font = LoadFontEx("assets/fonts/Roboto-Regular.ttf", FONT_SIZE, nullptr, 0);
	if (!IsFontValid(guiCtx.font))
		return false;

	GuiLoadStyleAshes();
	GuiSetFont(guiCtx.font);
	GuiSetStyle(DEFAULT, TEXT_SIZE, FONT_SIZE);

	guiCtx.datasets_filepaths = get_datasets_file_paths();

	guiCtx.eval_params.output_error_heatmap = true;

	guiCtx.rt = LoadRenderTexture(640 + 640, 480 + 240);
	if (!IsRenderTextureValid(guiCtx.rt))
		return false;

	SetTextureFilter(guiCtx.rt.texture, TEXTURE_FILTER_BILINEAR);

	guiCtx.heatmap_shader = LoadShader(nullptr, "assets/shaders/heatmap.glsl");
	if (!IsShaderValid(guiCtx.heatmap_shader))
		return false;

	return process_frame(guiCtx);
}

//----------------------------------------------------------------------
// UI drawing

static void draw_viewports(UIContext& c)
{
	// Layout:
	// Left : heatmap (full size)
	// Right: depth / gt / estimated (stacked, half scale)

	Point depthPos = {c.main_tex.width, 0};
	Point gtPos = depthPos + Point{0, static_cast<int>(c.depth_tex.height * 0.5f)};
	Point estPos = gtPos + Point{0, static_cast<int>(c.gt_tex.height * 0.5f)};

	// Heatmap with shader.
	BeginShaderMode(c.heatmap_shader);
	ui_draw_texture(c.main_tex, 0, 0, 1.0f, true);
	EndShaderMode();

	// Side views (scaled).
	ui_draw_texture(c.depth_tex, depthPos.x, depthPos.y, 0.5f, true);
	ui_draw_texture(c.gt_tex, gtPos.x, gtPos.y, 0.5f, true);
	ui_draw_texture(c.est_tex, estPos.x, estPos.y, 0.5f, true);

	// Titles.
	draw_viewport_title(0.0f, 0.0f,
	                    static_cast<float>(c.main_tex.width), static_cast<float>(c.main_tex.height),
	                    TextFormat("ANGLE ERROR HEATMAP (%0.0f --> %0.0f deg)", c.eval_metrics.min_deg, c.eval_metrics.max_deg));

	draw_viewport_title(static_cast<float>(depthPos.x), static_cast<float>(depthPos.y),
	                    static_cast<float>(c.depth_tex.width) * kSecondaryViewportScale,
	                    static_cast<float>(c.depth_tex.height) * kSecondaryViewportScale,
	                    "DEPTH");

	draw_viewport_title(static_cast<float>(gtPos.x), static_cast<float>(gtPos.y),
	                    static_cast<float>(c.gt_tex.width) * kSecondaryViewportScale,
	                    static_cast<float>(c.gt_tex.height) * kSecondaryViewportScale,
	                    "GT NORMALS");

	draw_viewport_title(static_cast<float>(estPos.x), static_cast<float>(estPos.y),
	                    static_cast<float>(c.est_tex.width) * kSecondaryViewportScale,
	                    static_cast<float>(c.est_tex.height) * kSecondaryViewportScale,
	                    "EST NORMALS");
}

static void draw_controls(UIContext& c)
{
	begin_gui(c);

	// Frame slider (bottom of heatmap area).
	Rectangle guiRect = {
		0.0f, 5.0f + static_cast<float>(c.main_tex.height), static_cast<float>(c.main_tex.width), 24
	};
	Rectangle sliderRect = guiRect;
	sliderRect.x += 5;
	sliderRect.width -= 200;

	float current_frame = static_cast<float>(c.current_frame);
	if (GuiSlider(sliderRect,
	              nullptr,
	              TextFormat("Frame #%i of %i", c.current_frame, c.dataset.params.num_frames),
	              &current_frame,
	              1.0f,
	              static_cast<float>(c.dataset.params.num_frames)))
	{
		c.current_frame = static_cast<int>(std::round(current_frame));
		process_frame(c);
		std::this_thread::sleep_for(std::chrono::microseconds(500));
	}

	// Filter selection.
	Rectangle filterRect = guiRect;
	filterRect.x += 5;
	filterRect.y += 40;

	GuiLabel(filterRect, "Filters:");
	filterRect.x += 50;
	filterRect.y += 30;
	filterRect.width = 24;

	bool checked = (c.est_params.filter == D2NEstimatorParams::DerivativeFilter::Sobel);
	if (GuiCheckBox(filterRect, "Sobel", &checked))
	{
		c.est_params.filter = D2NEstimatorParams::DerivativeFilter::Sobel;
		process_frame(c);
	}

	filterRect.y += 30;
	checked = (c.est_params.filter == D2NEstimatorParams::DerivativeFilter::Scharr);
	if (GuiCheckBox(filterRect, "Scharr", &checked))
	{
		c.est_params.filter = D2NEstimatorParams::DerivativeFilter::Scharr;
		c.est_params.ksize = 3;
		process_frame(c);
	}

	filterRect.y += 30;
	checked = (c.est_params.filter == D2NEstimatorParams::DerivativeFilter::Prewitt);
	if (GuiCheckBox(filterRect, "Prewitt", &checked))
	{
		c.est_params.filter = D2NEstimatorParams::DerivativeFilter::Prewitt;
		c.est_params.ksize = 3;
		process_frame(c);
	}

	// Optional Sobel kernel selection.
	if (c.est_params.filter == D2NEstimatorParams::DerivativeFilter::Sobel)
	{
		Rectangle kernelRect = filterRect;
		kernelRect.x = 5;
		kernelRect.y += 40;
		kernelRect.width = 200;

		GuiLabel(kernelRect, "Kernel (Sobel):");

		kernelRect.width = 24;
		kernelRect.y += 30;
		kernelRect.x += 50;

		checked = (c.est_params.ksize == 1);
		if (GuiCheckBox(kernelRect, "1", &checked))
		{
			c.est_params.ksize = 1;
			process_frame(c);
		}

		kernelRect.x += 60;
		checked = (c.est_params.ksize == 3);
		if (GuiCheckBox(kernelRect, "3", &checked))
		{
			c.est_params.ksize = 3;
			process_frame(c);
		}

		kernelRect.x += 60;
		checked = (c.est_params.ksize == 5);
		if (GuiCheckBox(kernelRect, "5", &checked))
		{
			c.est_params.ksize = 5;
			process_frame(c);
		}

		kernelRect.x += 60;
		checked = (c.est_params.ksize == 7);
		if (GuiCheckBox(kernelRect, "7", &checked))
		{
			c.est_params.ksize = 7;
			process_frame(c);
		}
	}

	// Shows the validity mask
	Rectangle maskRect = guiRect;
	maskRect.width = 24.0f;
	maskRect.x += 450;
	maskRect.y += 70;
	if (GuiCheckBox(maskRect, "Show Mask", &c.show_mask))
	{
		process_frame(c);
	}

	// Metrics panel (right side).
	Rectangle panel = {
		static_cast<float>(c.main_tex.width) + static_cast<float>(c.depth_tex.width) * 0.5f + 5.0f, 5.0f, 320.0f,
		24.0f
	};

	GuiLabel(panel, TextFormat("Dataset: %s", c.dataset.name.c_str()));

	panel.y += 50;
	GuiLabel(panel, "Angular error (deg):");

	panel.x += 10;
	panel.y += 30;
	GuiLabel(panel, TextFormat("MAE: %0.3f", c.eval_metrics.mae_deg));
	panel.y += 30;
	GuiLabel(panel, TextFormat("Median: %0.3f", c.eval_metrics.median_deg));
	panel.y += 30;
	GuiLabel(panel, TextFormat("StdDev: %0.3f", c.eval_metrics.std_deg));

	panel.x -= 10;
	panel.y += 50;
	GuiLabel(panel, "Percentage below threshold:");

	panel.x += 10;
	panel.y += 30;
	GuiLabel(panel, TextFormat("<  5 deg: %0.0f %%", c.eval_metrics.pct_below_5deg));
	panel.y += 30;
	GuiLabel(panel, TextFormat("< 10 deg: %0.0f %%", c.eval_metrics.pct_below_10deg));
	panel.y += 30;
	GuiLabel(panel, TextFormat("< 20 deg: %0.0f %%", c.eval_metrics.pct_below_20deg));

	panel.x -= 10;
	panel.y += 80;
	GuiLabel(panel, "Dataset:");

	Rectangle datasetRect{};
	datasetRect.x = panel.x;
	datasetRect.y = panel.y + 30;
	datasetRect.width = 200;
	datasetRect.height = 24;

	float current_dataset_idx = static_cast<float>(c.current_dataset_idx);
	if (GuiSlider(datasetRect,
	              nullptr,
	              TextFormat("#%i of %i", c.current_dataset_idx + 1, static_cast<int>(c.datasets_filepaths.size())),
	              &current_dataset_idx,
	              0.0f,
	              static_cast<float>(c.datasets_filepaths.size() - 1)))
	{
		c.current_dataset_idx = static_cast<int>(std::round(current_dataset_idx));
		c.current_frame = 1;
		process_frame(c);
		std::this_thread::sleep_for(std::chrono::microseconds(500));
	}


	end_gui();
}

void process_keyboard(UIContext& c)
{
	if (IsKeyPressed(KEY_LEFT) && c.current_frame > 1)
	{
		c.current_frame -= 1;
		process_frame(c);
	}
	else if (IsKeyPressed(KEY_RIGHT) && c.current_frame < c.dataset.params.num_frames)
	{
		c.current_frame += 1;
		process_frame(c);
	}
	else if (IsKeyPressed(KEY_UP) && c.current_dataset_idx > 0)
	{
		c.current_dataset_idx -= 1;
		c.current_frame = 1;
		process_frame(c);
	}
	else if (IsKeyPressed(KEY_DOWN) && c.current_dataset_idx < (int)c.datasets_filepaths.size() - 1)
	{
		c.current_dataset_idx += 1;
		c.current_frame = 1;
		process_frame(c);
	}
}

// -------------------------------------------------------------------------------

bool ui_draw(UIContext& c)
{
	BeginTextureMode(c.rt);
	ClearBackground(BLANK);

	// 1) Viewports
	draw_viewports(c);

	// 2) Controls + stats
	draw_controls(c);

	EndTextureMode();

	// Present final RT to the screen.
	ui_draw_texture_fit(c.rt.texture);

	// Handles keyboard shortcuts
	process_keyboard(c);

	return false;
}

//----------------------------------------------------------------------

void ui_free(UIContext& guiCtx)
{
	GuiSetFont(GetFontDefault());

	if (IsFontValid(guiCtx.font))
	{
		UnloadFont(guiCtx.font);
		guiCtx.font = {};
	}

	dataset_close(guiCtx.dataset);

	if (IsRenderTextureValid(guiCtx.rt))
	{
		UnloadRenderTexture(guiCtx.rt);
		guiCtx.rt = {};
	}

	if (IsShaderValid(guiCtx.heatmap_shader))
	{
		UnloadShader(guiCtx.heatmap_shader);
		guiCtx.heatmap_shader = {};
	}

	if (IsTextureValid(guiCtx.depth_tex))
	{
		UnloadTexture(guiCtx.depth_tex);
		guiCtx.depth_tex = {};
	}

	if (IsTextureValid(guiCtx.est_tex))
	{
		UnloadTexture(guiCtx.est_tex);
		guiCtx.est_tex = {};
	}

	if (IsTextureValid(guiCtx.gt_tex))
	{
		UnloadTexture(guiCtx.gt_tex);
		guiCtx.gt_tex = {};
	}

	if (IsTextureValid(guiCtx.main_tex))
	{
		UnloadTexture(guiCtx.main_tex);
		guiCtx.main_tex = {};
	}
}

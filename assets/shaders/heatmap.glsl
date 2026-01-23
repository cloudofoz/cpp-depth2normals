/* ***********************************************************
 *
 * Description:
 *  heatmap.glsl: fragment shader used to visualize an angle-error map
 *  as a colored heatmap.
 *
 *  Input  : a single-channel texture where each pixel encodes an error value
 *           already normalized in the [0, 1] range.
 *  Output : an RGB color produced by a "Jet-like" colormap (blue -> cyan -> green
 *           -> yellow -> red).
 *
 * Notes:
 *  - raylib provides the default varying inputs (fragTexCoord, fragColor)
 *    and standard uniforms (texture0, colDiffuse).
 *  - this shader assumes the error is stored in the RED channel (texel.r).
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


#version 330

// Inputs from raylib default vertex shader
in vec2 fragTexCoord;
in vec4 fragColor;

// raylib standard uniforms
uniform sampler2D texture0;
uniform vec4 colDiffuse;

out vec4 finalColor;

// "Jet-like" colormap: maps t in [0,1] to a color going from blue to red.
// This is a simple, piecewise-linear approximation:
//   0.00 -> blue
//   0.25 -> cyan
//   0.50 -> green
//   0.75 -> yellow
//   1.00 -> red
vec3 heatmapJet(float t)
{
    // Clamp protects us from accidental values outside [0,1].
    t = clamp(t, 0.0, 1.0);

    if (t < 0.25)
    {
        // blue -> cyan
        float u = t / 0.25;
        return mix(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 1.0), u);
    }
    else if (t < 0.50)
    {
        // cyan -> green
        float u = (t - 0.25) / 0.25;
        return mix(vec3(0.0, 1.0, 1.0), vec3(0.0, 1.0, 0.0), u);
    }
    else if (t < 0.75)
    {
        // green -> yellow
        float u = (t - 0.50) / 0.25;
        return mix(vec3(0.0, 1.0, 0.0), vec3(1.0, 1.0, 0.0), u);
    }
    else
    {
        // yellow -> red
        float u = (t - 0.75) / 0.25;
        return mix(vec3(1.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), u);
    }
}

void main()
{
    vec4 texel = texture(texture0, fragTexCoord) * colDiffuse * fragColor;

    // Read the normalized error value in [0,1].
    float v = texel.r;

    // Convert scalar error into a colored heatmap value.
    vec3 col = heatmapJet(v);

    finalColor = vec4(col, 1.0);
}

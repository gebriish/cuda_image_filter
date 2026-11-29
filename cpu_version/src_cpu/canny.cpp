#include "filters.h"
#include <cmath>
#include <vector>

// Stage 1a: Grayscale + Horizontal Gaussian Blur
static void
canny_blur_h(const uint8_t *in,
             float *tmp,
             int width, int height, int radius,
             const std::vector<float> &weights)
{
  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k)
      {
        int gx = clampi(x + k, 0, width - 1);
        int gi = 3 * (y * width + gx);
        // Rec. 601 Luma conversion
        float gray = 0.299f * in[gi + 0] + 0.587f * in[gi + 1] + 0.114f * in[gi + 2];
        acc += weights[k + radius] * gray;
      }
      tmp[y * width + x] = acc;
    }
  }
}

// Stage 1b: Vertical Gaussian Blur
static void
canny_blur_v(const float *tmp,
             float *smooth,
             int width, int height, int radius,
             const std::vector<float> &weights)
{
  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k)
      {
        int sy = clampi(y + k, 0, height - 1);
        acc += weights[k + radius] * tmp[sy * width + x];
      }
      smooth[y * width + x] = acc;
    }
  }
}

// Stage 2: Sobel Gradient Magnitude & Quantized Direction (0=0°, 1=45°, 2=90°, 3=135°)
static void
canny_sobel(const float *smooth,
            float *mag,
            uint8_t *dir,
            int width, int height)
{
  for (int y = 0; y < height; ++y)
  {
    int ym1 = clampi(y - 1, 0, height - 1);
    int yp1 = clampi(y + 1, 0, height - 1);

    for (int x = 0; x < width; ++x)
    {
      int xm1 = clampi(x - 1, 0, width - 1);
      int xp1 = clampi(x + 1, 0, width - 1);

      float p00 = smooth[ym1 * width + xm1];
      float p01 = smooth[ym1 * width + x];
      float p02 = smooth[ym1 * width + xp1];

      float p10 = smooth[y * width + xm1];
      float p12 = smooth[y * width + xp1];

      float p20 = smooth[yp1 * width + xm1];
      float p21 = smooth[yp1 * width + x];
      float p22 = smooth[yp1 * width + xp1];

      float gx = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;
      float gy = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;

      int idx = y * width + x;
      mag[idx] = std::hypotf(gx, gy);

      // Quantize gradient angle into 4 bins
      float angle = std::atan2(gy, gx) * (180.0f / 3.14159265f);
      if (angle < 0.0f) angle += 180.0f;

      if ((angle < 22.5f) || (angle >= 157.5f))
        dir[idx] = 0; // Horizontal edge (0°) -> compare left/right
      else if (angle < 67.5f)
        dir[idx] = 1; // Diagonal (45°) -> compare top-right/bottom-left
      else if (angle < 112.5f)
        dir[idx] = 2; // Vertical edge (90°) -> compare top/bottom
      else
        dir[idx] = 3; // Diagonal (135°) -> compare top-left/bottom-right
    }
  }
}

// Stage 3: Non-Maximum Suppression (1-pixel edge thinning)
static void
canny_nms(const float *mag,
          const uint8_t *dir,
          float *nms,
          int width, int height)
{
  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      int idx = y * width + x;
      if (x == 0 || x == width - 1 || y == 0 || y == height - 1)
      {
        nms[idx] = 0.0f;
        continue;
      }

      float m = mag[idx];
      float m1 = 0.0f, m2 = 0.0f;

      switch (dir[idx])
      {
        case 0: // 0°
          m1 = mag[y * width + (x - 1)];
          m2 = mag[y * width + (x + 1)];
          break;
        case 1: // 45°
          m1 = mag[(y - 1) * width + (x + 1)];
          m2 = mag[(y + 1) * width + (x - 1)];
          break;
        case 2: // 90°
          m1 = mag[(y - 1) * width + x];
          m2 = mag[(y + 1) * width + x];
          break;
        case 3: // 135°
          m1 = mag[(y - 1) * width + (x - 1)];
          m2 = mag[(y + 1) * width + (x + 1)];
          break;
      }

      nms[idx] = (m >= m1 && m >= m2) ? m : 0.0f;
    }
  }
}

// Stage 4: Double Threshold + 8-Neighbor Hysteresis -> RGB Output
static void
canny_hysteresis(const float *nms,
                 uint8_t *out,
                 int width, int height,
                 float low_thresh, float high_thresh)
{
  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      int idx = y * width + x;
      float v = nms[idx];
      uint8_t edge = 0;

      if (v >= high_thresh)
      {
        edge = 255;
      }
      else if (v >= low_thresh && x > 0 && x < width - 1 && y > 0 && y < height - 1)
      {
        // Promote weak edge if any 8-connected neighbor is a strong edge
        for (int dy = -1; dy <= 1; ++dy)
        {
          for (int dx = -1; dx <= 1; ++dx)
          {
            if (nms[(y + dy) * width + (x + dx)] >= high_thresh)
            {
              edge = 255;
              break;
            }
          }
          if (edge) break;
        }
      }

      int oi = 3 * idx;
      out[oi + 0] = edge;
      out[oi + 1] = edge;
      out[oi + 2] = edge;
    }
  }
}

static std::vector<float>
canny_build_weights(int radius, float sigma)
{
  std::vector<float> weights(2 * radius + 1);
  float sum = 0.0f;

  for (int k = -radius; k <= radius; ++k)
  {
    float w = std::exp(-(float)(k * k) / (2.0f * sigma * sigma));
    weights[k + radius] = w;
    sum += w;
  }
  for (int k = 0; k <= 2 * radius; ++k)
    weights[k] /= sum;

  return weights;
}

void
filter_run_canny(const Params *p, const uint8_t *h_in, uint8_t *h_out, int w, int h)
{
  int radius  = (p->radius > 0) ? clampi(p->radius, 1, MAX_RADIUS) : 2;
  float sigma = (p->sigma > 0.0f) ? p->sigma : 1.4f;

  float high_thresh = 120.0f;
  float low_thresh  = 50.0f;

  std::vector<float> weights = canny_build_weights(radius, sigma);

  size_t num_pixels = (size_t)w * h;
  std::vector<float> tmp(num_pixels);
  std::vector<float> smooth(num_pixels);
  std::vector<float> mag(num_pixels);
  std::vector<float> nms(num_pixels);
  std::vector<uint8_t> dir(num_pixels);

  canny_blur_h(h_in, tmp.data(), w, h, radius, weights);
  canny_blur_v(tmp.data(), smooth.data(), w, h, radius, weights);
  canny_sobel(smooth.data(), mag.data(), dir.data(), w, h);
  canny_nms(mag.data(), dir.data(), nms.data(), w, h);
  canny_hysteresis(nms.data(), h_out, w, h, low_thresh, high_thresh);
}

#include "filters.h"
#include <cstring>
#include <cmath>
#include <vector>

void
filter_run_blur(const Params *p, const uint8_t *in, uint8_t *out, int w, int h)
{
  int radius = clampi(p->radius, 0, MAX_RADIUS);
  if (radius == 0)
  {
    std::memcpy(out, in, (size_t)w * h * 3 * sizeof(uint8_t));
    return;
  }

  float sigma = p->sigma;
  if (sigma <= 0.0f) sigma = std::fmax((float)radius / 2.0f, 0.8f);

  std::vector<float> weights(2 * radius + 1);
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k)
  {
    float wt = std::exp(-(float)(k * k) / (2.0f * sigma * sigma));
    weights[k + radius] = wt;
    sum += wt;
  }
  for (float &wt : weights) wt /= sum;

  std::vector<float> tmp((size_t)w * h * 3);

  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      float acc[3] = {0.0f, 0.0f, 0.0f};
      for (int k = -radius; k <= radius; ++k)
      {
        float wt = weights[k + radius];
        int gx = clampi(x + k, 0, w - 1);
        int gi = 3 * (y * w + gx);
        acc[0] += wt * in[gi + 0];
        acc[1] += wt * in[gi + 1];
        acc[2] += wt * in[gi + 2];
      }
      int i = 3 * (y * w + x);
      tmp[i + 0] = acc[0];
      tmp[i + 1] = acc[1];
      tmp[i + 2] = acc[2];
    }
  }

  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      float acc[3] = {0.0f, 0.0f, 0.0f};
      for (int k = -radius; k <= radius; ++k)
      {
        float wt = weights[k + radius];
        int gy = clampi(y + k, 0, h - 1);
        int gi = 3 * (gy * w + x);
        acc[0] += wt * tmp[gi + 0];
        acc[1] += wt * tmp[gi + 1];
        acc[2] += wt * tmp[gi + 2];
      }
      int i = 3 * (y * w + x);
      for (int c = 0; c < 3; ++c)
      {
        float v = acc[c] + 0.5f;
        out[i + c] = (uint8_t)std::fmin(std::fmax(v, 0.0f), 255.0f);
      }
    }
  }
}

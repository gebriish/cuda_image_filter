#include "filters.h"
#include <cstring>

void
filter_run_median(const Params *p, const uint8_t *in, uint8_t *out, int w, int h)
{
  int radius = clampi(p->radius, 0, MAX_RADIUS);
  if (radius == 0)
  {
    std::memcpy(out, in, (size_t)w * h * 3 * sizeof(uint8_t));
    return;
  }

  const int window_area = (2 * radius + 1) * (2 * radius + 1);
  const int median_pos  = window_area / 2;

  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      int out_idx = 3 * (y * w + x);

      // Compute exact median per RGB channel via 256-bin histogram
      for (int c = 0; c < 3; ++c)
      {
        uint32_t hist[256] = {0};

        for (int dy = -radius; dy <= radius; ++dy)
        {
          int gy = clampi(y + dy, 0, h - 1);
          int row_offset = gy * w;

          for (int dx = -radius; dx <= radius; ++dx)
          {
            int gx = clampi(x + dx, 0, w - 1);
            int gi = 3 * (row_offset + gx) + c;
            hist[in[gi]]++;
          }
        }

        int count = 0;
        uint8_t median_val = 0;
        for (int v = 0; v < 256; ++v)
        {
          count += hist[v];
          if (count > median_pos)
          {
            median_val = (uint8_t)v;
            break;
          }
        }

        out[out_idx + c] = median_val;
      }
    }
  }
}

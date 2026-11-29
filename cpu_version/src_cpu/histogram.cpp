#include "filters.h"
#include <string.h>

static void histogram_build(const uint8_t *in, uint32_t *hist, int w, int h){

  for(int x=0;x<w;x++){
      for(int y=0;y<h;y++){
        int i = 3 * (y * w + x);
        uint8_t r = in[i + 0];
        uint8_t g = in[i + 1];
        uint8_t b = in[i + 2];

        float z = (0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
        uint32_t val = (z > 255.0f) ? 255u : (uint32_t)z;
        
        hist[val]++;
  }

}
}

static void
cdf_build(const uint32_t *hist, uint8_t *fval, int total_pixels)
{
  uint32_t cdf[256];
  uint32_t cdf_min=0;
    
  uint32_t sum=0;
  int y=0;
  for(int i=0;i<256;i++)
      {
          sum+=hist[i];
          cdf[i]=sum;
          if(cdf[i]>0 && y==0){
              cdf_min=cdf[i];
              y=1;
          }
      }

    for(int i=0;i<256;i++){
        float num = (cdf[i] > cdf_min) ? float(cdf[i] - cdf_min): 0.0f;
        float den = (float)(total_pixels - cdf_min);
        float val = 0;
        if (den != 0) val = (num / den) * 255.0f + 0.5f;
        if(val>255.0f) val=255.0f;
        fval[i] = (uint8_t)val;
    }
}

static void
writeback_histogram(const uint8_t *in, uint8_t *out, const uint8_t *fval, int w, int h)
{
  for(int x=0;x<w;x++){
      for(int y=0;y<h;y++){
        int idx = 3 * (y * w + x);
        uint8_t r = in[idx + 0];
        uint8_t g = in[idx + 1];
        uint8_t b = in[idx + 2];

        float z = (0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
        uint32_t val = (z > 255.0f) ? 255u : (uint32_t)z;

        float new_val = fval[val];
        float scale = 1;
        if (z != 0.5f) scale = new_val / (z - 0.5f);

        for (int i = 0; i < 3; i++)
         {
            float v;
            uint8_t update;
            if (i == 0) v = r * scale;
            if (i == 1) v = g * scale;
            if (i == 2) v = b * scale;

            v += 0.5f;
            if (v <= 0.0f)        update = 0;
            else if (v >= 255.0f) update = 255;
            else                  update = (uint8_t)v;
            out[idx + i] = update;
          }
      }
  }
}

void
filter_run_histogram(const Params *p, const uint8_t *in, uint8_t *out, int w, int h)
{
  
  int total_pixels = w * h;

  uint32_t hist[256];
  uint8_t  final_vals[256];
    memset(hist,0,256*sizeof(uint32_t));
   histogram_build(in, hist, w, h);
   cdf_build(hist, final_vals, total_pixels);
    writeback_histogram(in, out, final_vals, w, h);

}

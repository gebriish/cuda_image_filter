#include "filters.h"
#include <math.h>


void
filter_run_gamma(const Params *p, const uint8_t *in, uint8_t *out, int w, int h)
{
    for(int x=0;x<w;x++){
        for(int y=0;y<h;y++){
            int i = 3 * (y * w + x);
        for (int j = 0; j < 3; j++)
            {
            float normal_val = in[i + j] / 255.0f;
            float correction = powf(normal_val, p->gamma_val);
            out[i + j] = (uint8_t)(correction * 255.0f);
            }
        }
    }


}

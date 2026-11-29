#include "filters.h"


void
filter_run_brightness(const Params *p, const uint8_t *in, uint8_t *out, int w, int h)
{
    for(int x=0;x<w;x++){
        for(int y=0;y<h;y++){

            int i = 3 * (y * w + x);
            for (int j = 0; j < 3; j++)
            {
                int val = in[i + j] + p->brightness;
                val = std::max(0, std::min(255, val));
                out[i + j] = (uint8_t)val;
            }
    }
    }
}

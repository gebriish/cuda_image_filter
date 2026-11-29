#pragma once
#include <stdint.h>

#define MAX_RADIUS 255

// raw values from the command line, passed straight to the run functions
struct Params
{
  int   radius;
  float sigma;
  float sharpness;
  float brightness;
  float gamma_val;
};

typedef void (*FilterRunFn)(const Params *p, const uint8_t *in, uint8_t *out, int w, int h);

struct FilterDesc
{
  const char  *name;
  const char  *params_help;
  FilterRunFn  run;
};

 static inline int
clampi(int v, int lo, int hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}


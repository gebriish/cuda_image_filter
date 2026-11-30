#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <cmath>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "filters.h"

// unity build
#include "blur.cu"
#include "kuwahara.cu"
#include "histogram.cu"
#include "brightness.cu"
#include "gamma.cu"
#include "median.cu"
#include "canny.cu"

struct Image
{
  uint8_t *raw;
  int32_t width;
  int32_t height;
};

static const FilterDesc filter_descs[FILTER_COUNT] =
{
  { "none", "", 0 },   // FILTER_NONE
#define X(kind, name, help, run) { name, help, run },
  FILTER_TABLE(X)
#undef X
};

static FilterKind
filter_from_name(const char *name)
{
  for (int k = 1; k < FILTER_COUNT; ++k)
    if (strcmp(filter_descs[k].name, name) == 0) return (FilterKind)k;
  return FILTER_NONE;
}

// if `arg` starts with `key`, returns pointer to the text after it, else NULL
static const char *opt_value(const char *arg, const char *key)
{
  size_t n = strlen(key);
  return strncmp(arg, key, n) == 0 ? arg + n : 0;
}

static void print_help(FILE *out)
{
  fprintf(out, "usage:\n  img_filter <file_name> -filter:<filter> [options]\n\n"
               "filters:\n");
  
  for (int k = 1; k < FILTER_COUNT; ++k)
  	fprintf(out, "  -filter:%-10s %s\n", filter_descs[k].name, filter_descs[k].params_help);
  
  fprintf(out,
          "\n"
          "other options:\n"
          "  -out:<path>   output png (default: out.png)\n");
}

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    fprintf(stderr, "usage error: img_filter <file_name> [options]\n"
        "run `img_filter -help` to see list of options.\n");
    return 1;
  }

  const char *first_arg = argv[1];

  if (strcmp(first_arg, "-help") == 0)
  {
    print_help(stdout);
    return 0;
  }

  FilterKind  kind     = FILTER_NONE;
  const char *out_path = "out.png";
  Params      params   = { 4, 2.0f, 8.0f, 0.0f, 1.0f };

  for (int i = 2; i < argc; ++i)
  {
    const char *opt = argv[i];
    const char *v;

    if ((v = opt_value(opt, "-filter:")))
    {
      kind = filter_from_name(v);
      if (kind == FILTER_NONE)
      {
        fprintf(stderr, "option error: unknown filter `%s`.\n", v);
        return 1;
      }
    }
    else if ((v = opt_value(opt, "-radius:")))     params.radius     = atoi(v);
    else if ((v = opt_value(opt, "-sigma:")))      params.sigma      = (float)atof(v);
    else if ((v = opt_value(opt, "-sharpness:")))  params.sharpness  = (float)atof(v);
    else if ((v = opt_value(opt, "-brightness:"))) params.brightness = (float)atof(v);
    else if ((v = opt_value(opt, "-gamma:")))      params.gamma_val  = (float)atof(v);
    else if ((v = opt_value(opt, "-out:")))        out_path          = v;
    else
    {
      fprintf(stderr, "option error: unknown option `%s`.\n", opt);
      return 1;
    }
  }

  if (kind == FILTER_NONE)
  {
    fprintf(stderr, "option error: no filter given, use -filter:<name>.\n");
    return 1;
  }
  if (params.radius < 1)   params.radius = 1;
  if (params.radius > 255) params.radius = 255;
  if (params.brightness < -255.0f) params.brightness = -255.0f;
  if (params.brightness >  255.0f) params.brightness =  255.0f;
  if (params.gamma_val < 0.1f) params.gamma_val = 0.1f;
  if (params.gamma_val > 5.0f) params.gamma_val = 5.0f;

  Image img = {0};
  {
    const int32_t desired_channels = 3;
    int32_t channels;
    img.raw = stbi_load(first_arg, &img.width, &img.height, &channels, desired_channels);

    if (img.raw == 0)
    {
      fprintf(stderr, "load error: failed to load image `%s`.\n", first_arg);
      return 1;
    }
  }

  const FilterDesc *desc = &filter_descs[kind];

  size_t bytes = (size_t)img.width * img.height * 3;
  uint8_t *d_in = 0, *d_out = 0;

  // CUDA events: all recorded on the default stream, so each interval
  // measures real GPU-side time between the two points
  cudaEvent_t ev_start, ev_h2d, ev_run, ev_d2h;
  cudaEventCreate(&ev_start);
  cudaEventCreate(&ev_h2d);
  cudaEventCreate(&ev_run);
  cudaEventCreate(&ev_d2h);

  cudaMalloc(&d_in,  bytes);
  cudaMalloc(&d_out, bytes);

  cudaEventRecord(ev_start);
  cudaMemcpy(d_in, img.raw, bytes, cudaMemcpyHostToDevice);
  cudaEventRecord(ev_h2d);

  // each filter_run_* launches its kernels (and does any internal allocs)
  // on the default stream, so ev_run marks the end of all of that work
  desc->run(&params, d_in, d_out, img.width, img.height);
  cudaEventRecord(ev_run);

  uint8_t *result = (uint8_t *)malloc(bytes);
  cudaMemcpy(result, d_out, bytes, cudaMemcpyDeviceToHost);
  cudaEventRecord(ev_d2h);
  cudaEventSynchronize(ev_d2h);

  float ms_h2d = 0.0f, ms_run = 0.0f, ms_d2h = 0.0f;
  cudaEventElapsedTime(&ms_h2d, ev_start, ev_h2d);
  cudaEventElapsedTime(&ms_run, ev_h2d,   ev_run);
  cudaEventElapsedTime(&ms_d2h, ev_run,   ev_d2h);
  printf("%s: H2D %.3f ms | filter %.3f ms | D2H %.3f ms (%dx%d, gpu)\n",
         desc->name, ms_h2d, ms_run, ms_d2h, img.width, img.height);

  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_h2d);
  cudaEventDestroy(ev_run);
  cudaEventDestroy(ev_d2h);

  if (!stbi_write_png(out_path, img.width, img.height, 3, result, img.width * 3))
  {
    fprintf(stderr, "write error: failed to write `%s`.\n", out_path);
    return 1;
  }
  printf("%s: wrote `%s`\n", desc->name, out_path);

  free(result);
  cudaFree(d_in);
  cudaFree(d_out);
  stbi_image_free(img.raw);
  return 0;
}

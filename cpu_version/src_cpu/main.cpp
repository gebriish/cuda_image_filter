#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <cmath>
#include <vector>
#include <chrono>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "filters.h"

// unity build
#include "blur.cpp"
#include "kuwahara.cpp"
#include "histogram.cpp"
#include "brightness.cpp"
#include "gamma.cpp"
#include "median.cpp"
#include "canny.cpp"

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
  std::vector<uint8_t> result(bytes);

  auto t0 = std::chrono::steady_clock::now();
  desc->run(&params, img.raw, result.data(), img.width, img.height);
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  printf("%s: %.2f ms (%dx%d, cpu)\n", desc->name, ms, img.width, img.height);

  if (!stbi_write_png(out_path, img.width, img.height, 3, result.data(), img.width * 3))
  {
    fprintf(stderr, "write error: failed to write `%s`.\n", out_path);
    stbi_image_free(img.raw);
    return 1;
  }
  printf("%s: wrote `%s`\n", desc->name, out_path);

  stbi_image_free(img.raw);
  return 0;
}

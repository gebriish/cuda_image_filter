# GPU-Accelerated Medical Image Enhancement and Processing Using CUDA

**Course:** GPU Programming (CS5658)

**Group I**

- Abhishek Ganesh Iyer - 112401002
- Gaureesh JR - 112401012
- P. Divya Darshni - 112401024

## Overview

Medical images such as X-rays, CT scans, and MRIs can suffer from low contrast, noise, poor brightness, and blurred edges. This project implements a collection of image-processing algorithms using CUDA and processes images with a GPU. Since many image operations can be performed independently for each pixel or pixel neighborhood, they are well suited to parallel GPU execution.

The project also includes a CPU implementation of the same filters so that CPU and GPU execution times can be compared directly.

## Implemented Algorithms

### GPU implementation

| Filter                 | Description                                                                                         |
| ---------------------- | --------------------------------------------------------------------------------------------------- |
| Gaussian blur          | Separates a Gaussian kernel into horizontal and vertical passes                                     |
| Median filter          | Replaces each pixel with the median value of its neighborhood                                       |
| Kuwahara filter        | Smooths regions while preserving edges                                                              |
| Histogram equalization | Redistributes grayscale intensity values to improve contrast                                        |
| Brightness             | Adjusts the brightness of every RGB channel                                                         |
| Gamma correction       | Applies a nonlinear intensity transformation                                                        |
| Canny edge detection   | Performs Gaussian smoothing, Sobel gradients, non-maximum suppression, thresholding, and hysteresis |

The Canny implementation uses a grayscale Rec. 601 conversion as part of its processing pipeline.

### CPU comparison implementation

The CPU build provides the same filters as the GPU implementation:

- Gaussian blur
- Median filter
- Kuwahara filter
- Histogram equalization
- Brightness
- Gamma correction
- Canny edge detection

## Repository Structure

```text
cuda_image_filter/
|-- src/                 CUDA and shared GPU source code
|   |-- main.cu          Image loading, CLI, and GPU timing
|   |-- blur.cu
|   |-- median.cu
|   |-- kuwahara.cu
|   |-- histogram.cu
|   |-- brightness.cu
|   |-- gamma.cu
|   `-- canny.cu
|-- cpu_version/         Sequential CPU implementation
|-- images/              Input images
|-- vendor/              stb_image and stb_image_write libraries
|-- bin/                 Compiled GPU executable
|-- build.sh             GPU build script
|-- gpu_report.pdf       Project report
`-- boy_*.png            Example GPU output images
```

## Requirements

- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit
- A C++ compiler supported by the CUDA toolchain
- A Unix-like shell

The project uses the header-only `stb_image` and `stb_image_write` libraries, which are included in this repository.

## Build

### GPU version

From the project directory:

```bash
./build.sh
```

This creates the executable at:

```text
bin/img_filter
```

The build script compiles [src/main.cu](src/main.cu) with `nvcc`.

### CPU comparison version

From the `cpu_version` directory:

```bash
cd cpu_version
./build.sh
```

This creates:

```text
bin/img_filter
```

The CPU executable is built with `g++`.

## Usage

The GPU executable accepts an input image followed by filter and parameter options:

```bash
./bin/img_filter <input-image> -filter:<filter> [options] -out:<output.png>
```

Display all available GPU filters and parameters:

```bash
./bin/img_filter -help
```

### Examples

Gaussian blur:

```bash
./bin/img_filter images/boy.jpeg -filter:blur -radius:4 -sigma:2.0 \
  -out:boy_blur.png
```

Median filter:

```bash
./bin/img_filter images/boy.jpeg -filter:median -radius:4 \
  -out:boy_median.png
```

Kuwahara filter:

```bash
./bin/img_filter images/boy.jpeg -filter:kuwahara -radius:4 -sharpness:8.0 \
  -out:boy_kuwahara.png
```

Histogram equalization:

```bash
./bin/img_filter images/boy.jpeg -filter:histogram \
  -out:boy_histogram.png
```

Brightness:

```bash
./bin/img_filter images/boy.jpeg -filter:brightness -brightness:40 \
  -out:boy_brightness.png
```

Gamma correction:

```bash
./bin/img_filter images/boy.jpeg -filter:gamma -gamma:1.4 \
  -out:boy_gamma.png
```

Canny edge detection:

```bash
./bin/img_filter images/boy.jpeg -filter:canny -radius:4 -sigma:2.0 \
  -out:boy_canny.png
```

The CPU executable uses the same command-line syntax and filter names:

```bash
cd cpu_version
./bin/img_filter ../images/boy.jpeg -filter:canny -radius:4 -sigma:2.0 \
  -out:boy_canny_cpu.png
```

## Parameter Reference

| Option                 | Range / type                                                                               | Default     |
| ---------------------- | ------------------------------------------------------------------------------------------ | ----------- |
| `-filter:<name>`     | `blur`, `kuwahara`, `histogram`, `brightness`, `gamma`, `median`, or `canny` | None        |
| `-radius:<n>`        | 1 to 255                                                                                   | 4           |
| `-sigma:<float>`     | Positive float                                                                             | 2.0         |
| `-sharpness:<float>` | Float                                                                                      | 8.0         |
| `-brightness:<n>`    | -255 to 255                                                                                | 0           |
| `-gamma:<float>`     | 0.1 to 5.0                                                                                 | 1.0         |
| `-out:<path>`        | Output PNG path                                                                            | `out.png` |

## Timing and Comparison

The GPU program measures three CUDA event intervals:

1. Host-to-device transfer time
2. GPU filter execution time
3. Device-to-host transfer time

For example, its output has the following format:

```text
gamma: H2D 0.123 ms | filter 0.456 ms | D2H 0.789 ms (1920x1080, gpu)
```

The CPU program measures the complete filter function using C++ steady-clock timing. To compare implementations fairly:

- Run both programs on the same images and dimensions
- Use the same filter parameters
- Repeat each measurement several times
- Record warm-up runs before timing
- Compare GPU kernel time separately from total GPU time
- Report image size and GPU/CPU hardware for reproducibility

The project report is available in [gpu_report.pdf](gpu_report.pdf).

## Example Outputs

| Filter           | Example                                 |
| ---------------- | --------------------------------------- |
| Gaussian blur    | [boy_blur.png](boy_blur.png)             |
| Brightness       | [boy_brightness.png](boy_brightness.png) |
| Canny edges      | [boy_canny.png](boy_canny.png)           |
| Gamma correction | [boy_gamma.png](boy_gamma.png)           |
| Median filter    | [boy_median.png](boy_median.png)         |

## Limitations

- Large median and Kuwahara radii can be computationally expensive, especially on the CPU.
- Canny hysteresis is implemented using a local neighbor check in the output kernel.
- The GPU timing report includes internal filter allocations and synchronizations in filter execution time.

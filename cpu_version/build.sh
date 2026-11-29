#!/bin/bash

mkdir -p bin

g++ ./src_cpu/main.cpp -o ./bin/img_filter -I ./vendor -lm


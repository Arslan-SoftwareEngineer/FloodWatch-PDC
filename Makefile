# FloodWatch Makefile -- make cpu | make gpu | make clean
MPICXX   ?= mpicxx
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++14 -Wall -Wno-unused-result
CUDA_HOME ?= /usr/local/cuda
NVCC     ?= $(CUDA_HOME)/bin/nvcc
# RTX 5060 = Blackwell, compute capability 12.0 (needs CUDA >= 12.8). PTX is embedded for forward compatibility.
GENCODE  ?= -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120
NVFLAGS  ?= -O3 -std=c++14 $(GENCODE) -lineinfo
PREC     ?=          # make PREC=-DUSE_DOUBLE for float64
SRC_COMMON = src/main.cpp src/solver_cpu.cpp
HDRS     = src/swe_core.h src/solver.h src/util.h

all: cpu
cpu: floodwatch_cpu
floodwatch_cpu: $(SRC_COMMON) $(HDRS)
	$(MPICXX) $(CXXFLAGS) $(PREC) $(SRC_COMMON) -o $@
gpu: floodwatch_gpu
solver_gpu.o: src/solver_gpu.cu $(HDRS)
	$(NVCC) $(NVFLAGS) $(PREC) -c $< -o $@
floodwatch_gpu: $(SRC_COMMON) solver_gpu.o $(HDRS)
	$(MPICXX) $(CXXFLAGS) $(PREC) -DUSE_CUDA $(SRC_COMMON) solver_gpu.o -o $@ \
	    -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart
clean:
	rm -f floodwatch_cpu floodwatch_gpu solver_gpu.o
.PHONY: all cpu gpu clean

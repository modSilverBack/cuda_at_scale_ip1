### 2. `Makefile` (For support files and scoring 50%)

This standard GNU Makefile handles compilation using `nvcc` and links necessary libraries (CUDA, NPP, and OpenCV).

```makefile
# Makefile for CUDA NPP Project

# Compiler and Flags
NVCC := /usr/local/cuda/bin/nvcc
CC := g++
NVCC_FLAGS := -std=c++17 -Xcompiler -O3 -gencode arch=compute_70,code=sm_70
LDFLAGS := -L/usr/local/cuda/lib64 -lcudart -lnppc -lnppicc -lnppig

# OpenCV Libraries (Adjust paths as needed for your lab environment)
OPENCV_INCLUDES := $(shell pkg-config --cflags opencv4)
OPENCV_LIBS := $(shell pkg-config --libs opencv4)

# Source and Object files
SRC := src/main.cpp
OBJ := src/main.o
TARGET := image_processor

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJ)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS) $(OPENCV_LIBS)

src/main.o: $(SRC)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@ $(OPENCV_INCLUDES)

clean:
	rm -f $(TARGET) $(OBJ) results/processed_image.jpg results/execution_log.txt
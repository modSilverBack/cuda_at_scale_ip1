# 🚀 CUDA at Scale Project: Parallel Image Processing

This project implements a high-performance image processing operation (specifically, **Gaussian Blur**) on a large image dataset using **NVIDIA CUDA** and the **NVIDIA Performance Primitives (NPP)** library.

## 🎯 Project Goal
To efficiently apply a computationally intensive kernel (Gaussian Blur) to a large image to demonstrate effective parallel execution on a GPU, fulfilling the requirement for processing a "few large pieces of data."

## ⚙️ How to Run the Project (CLI Arguments)

The compiled executable `image_processor` takes the following command-line arguments:

1.  **`<input_path>`**: Path to the source image file (e.g., `data/large_image.jpg`).
2.  **`<output_path>`**: Path where the processed image will be saved (e.g., `results/processed_image.jpg`).
3.  **`<kernel_size>`**: The size of the Gaussian kernel (e.g., `3`, `5`, or `7`).

**Example Execution:**

```bash
# 1. Run the convenience script
./run.sh data/large_image.jpg results/processed_image.jpg 5

# 2. Or, run the compiled binary directly
./image_processor data/large_image.jpg results/processed_image.jpg 5
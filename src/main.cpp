#include <iostream>
#include <fstream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <npp.h>
#include <cuda_runtime.h>

// Helper macro for checking CUDA/NPP calls
#define CHECK_NPP(status)                                                                       \
    if (status != NPP_SUCCESS) {                                                                \
        std::cerr << "NPP error at " << __FILE__ << ":" << __LINE__ << ": " << status << std::endl; \
        exit(EXIT_FAILURE);                                                                     \
    }

// Helper macro for checking CUDA calls
#define CHECK_CUDA(status)                                                                      \
    if (status != cudaSuccess) {                                                                \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " << cudaGetErrorString(status) << std::endl; \
        exit(EXIT_FAILURE);                                                                     \
    }

// Function to perform Gaussian Blur using NPP
void applyGaussianFilterNPP(const cv::Mat& h_src, cv::Mat& h_dst, int kernelSize) {
    // 1. Image Size and Pitch
    int width = h_src.cols;
    int height = h_src.rows;
    NppiSize oSizeROI = {width, height};

    // 2. Allocate Host Buffer for Kernel
    // Gaussian kernel is calculated by NPP internally, we only need a temporary buffer
    // Calculate required buffer size for NPP
    int pBufferSize = 0;
    CHECK_NPP(nppiFilterGaussianGetBufferSize(oSizeROI, kernelSize, NPP_32F, &pBufferSize));

    // 3. Allocate Device Memory (Source, Destination, and Buffer)
    Npp8u* d_src;
    Npp8u* d_dst;
    Npp8u* d_pBuffer;

    CHECK_CUDA(cudaMalloc((void**)&d_src, h_src.step * height));
    CHECK_CUDA(cudaMalloc((void**)&d_dst, h_dst.step * height));
    CHECK_CUDA(cudaMalloc((void**)&d_pBuffer, pBufferSize));

    // 4. Copy Host Image to Device
    CHECK_CUDA(cudaMemcpy(d_src, h_src.data, h_src.step * height, cudaMemcpyHostToDevice));

    // 5. Apply Gaussian Filter (8-bit unsigned, 3 channel, Planar)
    // NPP supports different image types. Using NPP_INTER_LINEAR for interpolation.
    CHECK_NPP(nppiFilterGaussian_8u_C3R(
        d_src, (int)h_src.step, // Source data pointer and pitch
        d_dst, (int)h_dst.step, // Destination data pointer and pitch
        oSizeROI,               // ROI size
        {kernelSize, kernelSize}, // Mask (Kernel) size
        NPP_INTER_LINEAR,
        d_pBuffer
    ));

    // 6. Copy Device Result back to Host
    CHECK_CUDA(cudaMemcpy(h_dst.data, d_dst, h_dst.step * height, cudaMemcpyDeviceToHost));

    // 7. Clean up Device Memory
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_dst));
    CHECK_CUDA(cudaFree(d_pBuffer));
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " <input_path> <output_path> <kernel_size>" << std::endl;
        return 1;
    }

    const std::string inputPath = argv[1];
    const std::string outputPath = argv[2];
    const int kernelSize = std::stoi(argv[3]);

    if (kernelSize % 2 == 0 || kernelSize < 3 || kernelSize > 15) {
        std::cerr << "Error: Kernel size must be odd and between 3 and 15." << std::endl;
        return 1;
    }

    // --- 1. Load Image ---
    cv::Mat h_src = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (h_src.empty()) {
        std::cerr << "Error: Could not open or find the image: " << inputPath << std::endl;
        return 1;
    }

    cv::Mat h_dst(h_src.size(), h_src.type());
    std::cout << "Image loaded. Size: " << h_src.cols << "x" << h_src.rows << ", Channels: " << h_src.channels() << std::endl;

    // --- 2. Process Image with NPP ---
    auto start = std::chrono::high_resolution_clock::now();
    
    // Check for a valid device
    int deviceCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "No CUDA devices found." << std::endl;
        return 1;
    }
    
    applyGaussianFilterNPP(h_src, h_dst, kernelSize);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;
    
    // --- 3. Save Output ---
    if (!cv::imwrite(outputPath, h_dst)) {
        std::cerr << "Error: Could not save the image: " << outputPath << std::endl;
        return 1;
    }

    // --- 4. Log Results ---
    std::cout << "Processing complete. Time taken: " << duration.count() << " seconds." << std::endl;
    std::cout << "Result saved to: " << outputPath << std::endl;
    
    // Append the performance data to the log file for "Proof of Execution"
    std::ofstream logFile("results/execution_log.txt", std::ios_base::app);
    if (logFile.is_open()) {
        logFile << "Algorithm: NPP Gaussian Filter (8u_C3R)" << std::endl;
        logFile << "Kernel Size: " << kernelSize << std::endl;
        logFile << "Image Size: " << h_src.cols << "x" << h_src.rows << std::endl;
        logFile << "GPU Processing Time (sec): " << duration.count() << std::endl;
        logFile.close();
    }

    return 0;
}
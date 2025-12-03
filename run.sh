#!/bin/bash

# Define directories
INPUT_FILE=${1:-data/large_image.jpg}
OUTPUT_FILE=${2:-results/processed_image.jpg}
KERNEL_SIZE=${3:-5}

echo "--- Building Project ---"
make clean
make

if [ $? -ne 0 ]; then
    echo "🚨 Build failed. Exiting."
    exit 1
fi

echo "--- Running Image Processor ---"
echo "Input: $INPUT_FILE"
echo "Output: $OUTPUT_FILE"
echo "Kernel Size: $KERNEL_SIZE x $KERNEL_SIZE"

# Create results directory if it doesn't exist
mkdir -p results

# Log execution start time
START_TIME=$(date +%s.%N)
echo "Start Time: $START_TIME" > results/execution_log.txt

# Execute the compiled program
./image_processor "$INPUT_FILE" "$OUTPUT_FILE" "$KERNEL_SIZE"

# Log execution end time and duration
END_TIME=$(date +%s.%N)
echo "End Time: $END_TIME" >> results/execution_log.txt
DURATION=$(echo "$END_TIME - $START_TIME" | bc)
echo "Execution Duration: ${DURATION} seconds" | tee -a results/execution_log.txt

echo "--- Execution Complete ---"
echo "Output saved to: $OUTPUT_FILE"
echo "Log saved to: results/execution_log.txt"
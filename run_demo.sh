#!/bin/bash

# RCPO Demo Runner Script
# This script sets up and runs the RCPO demo

echo "RCPO Demo Runner"
echo "================"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    exit 1
fi

# Check if we're in the right directory
if [ ! -f "demo.py" ]; then
    echo "Error: demo.py not found. Please run this script from the RCPO root directory."
    exit 1
fi

# Create necessary directories
echo "Creating directories..."
mkdir -p models logs plots

# Install dependencies if requirements.txt exists
if [ -f "requirements.txt" ]; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Run the demo
echo "Running RCPO demo..."
python3 demo.py

echo "Demo completed!"
echo "Check the generated files:"
echo "- demo_rcpo_model* (trained model)"
echo "- demo_constraint_plot.png (constraint visualization)"

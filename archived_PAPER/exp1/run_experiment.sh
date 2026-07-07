#!/bin/bash
# Run experiment with different configurations

# Create necessary directories
mkdir -p data/models
mkdir -p PAPER/exp1/results

# Install required packages if needed
# pip install nltk numpy scipy tqdm openai

# Set environment variables
# export OPENAI_API_KEY='your-api-key'

# Run with mock mode (no API calls)
echo "Running small test with mock GPT..."
python PAPER/exp1/src/experiment_runner.py --sample-size 10 --mock-gpt --domain-size 3

# Run with limited API calls
echo "Running small test with real GPT (limited API calls)..."
python PAPER/exp1/src/experiment_runner.py --sample-size 5 --max-api-calls 10 --domain-size 2

# For full experiment (uncomment when ready)
# echo "Running full experiment..."
# python PAPER/exp1/src/experiment_runner.py --sample-size 1000 --max-api-calls 100

echo "Experiment completed. Results are in PAPER/exp1/results/" 
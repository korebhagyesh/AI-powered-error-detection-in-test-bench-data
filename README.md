# AI-Powered Error and Anomaly Detection in Testbench Data

An automated machine learning pipeline designed to monitor time-series data from robotic testbenches, detecting sensor drifts, anomalies, and sudden dropouts using Python and Scikit-Learn.

## Project Structure
- `src/`: Contains core logic modules (`data_processor.py` for feature engineering and `detector.py` for the Isolation Forest model).
- `data/`: Stores raw time-series CSV sensor logs.
- `main.py`: Orchestration script to run the end-to-end detection pipeline.

## Getting Started
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
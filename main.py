from src.data_processor import DataProcessor
from src.detector import AnomalyDetector

def main():
    print("Initializing Testbench AI Error Detection Tool...")
    
    data_path = "data/sample_testbench_data.csv"
    processor = DataProcessor(data_path)
    df = processor.load_data()
    print(f"Loaded {len(df)} rows of testbench data.")
    
    df_features = processor.engineer_features(window_size=3)
    print("Feature engineering completed.")
    
    detector = AnomalyDetector(contamination=0.1)
    results = detector.fit_predict(df_features)
    
    anomalies = results[results['is_anomaly'] == True]
    print(f"Analysis complete. Detected {len(anomalies)} anomalies/drifts.")
    print(anomalies)

if __name__ == "__main__":
    main()
import pandas as pd
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self, contamination: float = 0.1):
        self.model = IsolationForest(contamination=contamination, random_state=42)

    def fit_predict(self, df: pd.DataFrame):
        predictions = self.model.fit_predict(df)
        df['anomaly'] = predictions
        df['is_anomaly'] = df['anomaly'].apply(lambda x: True if x == -1 else False)
        return df
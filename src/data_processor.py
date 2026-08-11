import pandas as pd
import numpy as np

class DataProcessor:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.filepath)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.df.set_index('timestamp', inplace=True)
        return self.df

    def engineer_features(self, window_size: int = 3):
        if self.df is None:
            raise ValueError("Data not loaded.")
        for col in self.df.columns:
            self.df[f'{col}_rolling_mean'] = self.df[col].rolling(window=window_size).mean()
            self.df[f'{col}_rolling_std'] = self.df[col].rolling(window=window_size).std()
        self.df.dropna(inplace=True)
        return self.df
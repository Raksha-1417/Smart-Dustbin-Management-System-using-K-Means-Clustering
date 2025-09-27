import pandas as pd
import numpy as np
from datetime import datetime

class DataPreprocessor:
    def __init__(self, csv_path='dustbin_data.csv'):
        self.csv_path = csv_path
    
    def extract_data(self):
        """Extract data from CSV file"""
        df = pd.read_csv(self.csv_path)
        return df
    
    def preprocess_data(self, df):
        """Convert timestamps and calculate fill rates"""
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(['bin_id', 'timestamp'])
        
        # Calculate fill rate per bin
        df['fill_rate'] = df.groupby('bin_id')['fill_level'].diff()
        df['fill_rate'] = df['fill_rate'].fillna(0)
        
        # Handle negative fill rates (bin emptied)
        df.loc[df['fill_rate'] < -50, 'fill_rate'] = 0
        
        # Add time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['days_since_start'] = (df['timestamp'] - df['timestamp'].min()).dt.days
        
        return df
    
    def create_features(self, df):
        """Create features for ML model"""
        features = []
        
        for bin_id in df['bin_id'].unique():
            bin_data = df[df['bin_id'] == bin_id].copy()
            
            # Rolling statistics
            bin_data['avg_fill_rate_24h'] = bin_data['fill_rate'].rolling(window=6, min_periods=1).mean()
            bin_data['max_fill_level_24h'] = bin_data['fill_level'].rolling(window=6, min_periods=1).max()
            
            features.append(bin_data)
        
        return pd.concat(features, ignore_index=True)
    
    def get_processed_data(self):
        """Main method to get processed data"""
        df = self.extract_data()
        df = self.preprocess_data(df)
        df = self.create_features(df)
        return df
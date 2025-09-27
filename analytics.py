import pandas as pd
import numpy as np
import joblib
from data_preprocessor import DataPreprocessor

class PredictiveAnalytics:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.kmeans = None
        self.regressor = None
        self.feature_names = None
        self.load_models()
    
    def load_models(self):
        """Load trained models"""
        try:
            self.kmeans = joblib.load('kmeans_model.pkl')
            self.regressor = joblib.load('regressor_model.pkl')
            self.feature_names = joblib.load('feature_names.pkl')
            print("Models loaded successfully")
        except FileNotFoundError:
            print("Models not found. Please run train_model.py first.")
    
    def get_current_status(self):
        """Get current fill levels and predictions"""
        df = self.preprocessor.get_processed_data()
        
        # Get latest data for each bin
        latest_data = df.groupby('bin_id').last().reset_index()
        
        # Add cluster predictions
        cluster_features = df.groupby('bin_id').agg({
            'fill_rate': ['mean', 'std'],
            'fill_level': ['mean', 'max', 'std']
        }).fillna(0)
        cluster_features.columns = ['_'.join(col) for col in cluster_features.columns]
        
        if self.kmeans:
            clusters = self.kmeans.predict(cluster_features)
            cluster_map = dict(zip(cluster_features.index, clusters))
            latest_data['cluster'] = latest_data['bin_id'].map(cluster_map)
        
        return latest_data
    
    def predict_fill_time(self, bin_data):
        """Predict days until bin is full"""
        if not self.regressor:
            return None
        
        # Prepare features
        features = bin_data[self.feature_names].fillna(0)
        prediction = self.regressor.predict([features])[0]
        
        return max(0, prediction)
    
    def get_predictions(self):
        """Get predictions for all bins"""
        current_data = self.get_current_status()
        predictions = []
        
        for _, bin_data in current_data.iterrows():
            days_until_full = self.predict_fill_time(bin_data)
            
            predictions.append({
                'bin_id': bin_data['bin_id'],
                'current_fill': bin_data['fill_level'],
                'days_until_full': days_until_full,
                'status': self.get_status(bin_data['fill_level'], days_until_full),
                'cluster': bin_data.get('cluster', 0)
            })
        
        return predictions
    
    def get_status(self, fill_level, days_until_full):
        """Determine bin status"""
        if fill_level >= 90:
            return 'CRITICAL'
        elif fill_level >= 70 or (days_until_full and days_until_full <= 1):
            return 'WARNING'
        else:
            return 'OK'
    
    def get_analytics_summary(self):
        """Get summary analytics"""
        predictions = self.get_predictions()
        
        total_bins = len(predictions)
        critical_bins = len([p for p in predictions if p['status'] == 'CRITICAL'])
        warning_bins = len([p for p in predictions if p['status'] == 'WARNING'])
        
        avg_fill = np.mean([p['current_fill'] for p in predictions])
        
        return {
            'total_bins': total_bins,
            'critical_bins': critical_bins,
            'warning_bins': warning_bins,
            'ok_bins': total_bins - critical_bins - warning_bins,
            'avg_fill_level': avg_fill,
            'predictions': predictions
        }
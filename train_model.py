import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from data_preprocessor import DataPreprocessor

class DustbinPredictor:
    def __init__(self):
        self.kmeans = None
        self.regressor = None
        self.preprocessor = DataPreprocessor()
    
    def train_clustering(self, df):
        """Train KMeans to group bins by fill patterns"""
        # Features for clustering: avg fill rate, max fill level, variance
        cluster_features = df.groupby('bin_id').agg({
            'fill_rate': ['mean', 'std'],
            'fill_level': ['mean', 'max', 'std']
        }).fillna(0)
        
        cluster_features.columns = ['_'.join(col) for col in cluster_features.columns]
        
        self.kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = self.kmeans.fit_predict(cluster_features)
        
        # Add cluster info back to dataframe
        bin_clusters = dict(zip(cluster_features.index, clusters))
        df['cluster'] = df['bin_id'].map(bin_clusters)
        
        return df
    
    def train_regression(self, df):
        """Train regression model to predict days until full"""
        # Prepare features
        feature_cols = ['fill_level', 'avg_fill_rate_24h', 'hour', 'day_of_week', 'cluster']
        X = df[feature_cols].fillna(0)
        
        # Target: days until bin reaches 90% (simplified)
        y = []
        for _, row in df.iterrows():
            current_fill = row['fill_level']
            avg_rate = max(row['avg_fill_rate_24h'], 0.1)  # Avoid division by zero
            days_until_full = max(0, (90 - current_fill) / (avg_rate * 6))  # 6 readings per day
            y.append(min(days_until_full, 10))  # Cap at 10 days
        
        y = np.array(y)
        
        # Train model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.regressor = RandomForestRegressor(n_estimators=100, random_state=42)
        self.regressor.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.regressor.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance - MAE: {mae:.2f}, R2: {r2:.2f}")
        
        return X.columns.tolist()
    
    def save_models(self):
        """Save trained models"""
        joblib.dump(self.kmeans, 'kmeans_model.pkl')
        joblib.dump(self.regressor, 'regressor_model.pkl')
        print("Models saved successfully")
    
    def train_and_save(self):
        """Main training pipeline"""
        print("Loading and preprocessing data...")
        df = self.preprocessor.get_processed_data()
        
        print("Training clustering model...")
        df = self.train_clustering(df)
        
        print("Training regression model...")
        feature_names = self.train_regression(df)
        
        # Save feature names for later use
        joblib.dump(feature_names, 'feature_names.pkl')
        
        self.save_models()
        print("Training completed!")

if __name__ == "__main__":
    predictor = DustbinPredictor()
    predictor.train_and_save()
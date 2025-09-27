import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_sample_csv():
    """Create sample dustbin_data.csv with realistic fill level data"""
    # Generate sample data for 5 bins over 30 days
    bins = ['BIN_001', 'BIN_002', 'BIN_003', 'BIN_004', 'BIN_005']
    start_date = datetime.now() - timedelta(days=30)
    
    data = []
    for bin_id in bins:
        current_fill = 0
        for day in range(30):
            for hour in range(0, 24, 4):  # Every 4 hours
                timestamp = start_date + timedelta(days=day, hours=hour)
                
                # Simulate fill rate (different patterns per bin)
                if bin_id == 'BIN_001':  # Fast filling
                    fill_increase = np.random.normal(8, 2)
                elif bin_id == 'BIN_002':  # Slow filling
                    fill_increase = np.random.normal(3, 1)
                else:  # Medium filling
                    fill_increase = np.random.normal(5, 1.5)
                
                current_fill = min(100, max(0, current_fill + fill_increase))
                
                # Reset when emptied (simulate collection)
                if current_fill > 90 and np.random.random() > 0.7:
                    current_fill = np.random.uniform(0, 10)
                
                data.append({
                    'bin_id': bin_id,
                    'timestamp': timestamp.isoformat(),
                    'fill_level': current_fill
                })
    
    df = pd.DataFrame(data)
    df.to_csv('dustbin_data.csv', index=False)
    print(f"Created dustbin_data.csv with {len(data)} records")

if __name__ == "__main__":
    create_sample_csv()
# Smart Dustbin Management System Using K-Means
This project implements a Smart Dustbin Management System using K-Means Clustering and also Random Forest Regression to optimize waste management. It predicts when bins will be full, groups them by fill behavior, and provides a dashboard for monitoring in real time.

----
## Installation
Install all dependicies using:

pip install -r requirements.txt

## How to Run
1. Generate sample dataset - python3 create_sample_data.py

2. Train ML models - python3 train_model.py

3. Visualize predictions - python3 visualize_predictions.py

4. Launch dashboard - python3 dashboard.py

## Project Files
- create_sample_data.py :Generate sample csv dataset
- data_preprocessor.py: Data extraction and preproessing
- train_model.py: ML model training pipeline
- analytics.py: Prediction and analytics engine 
- dashboard.py: Flask web dashboard
- templates/dashboard.html - Dashboard UI

## Models
- K-Means Clustering: Groups bins by fill patterns (fast / medium / slow)
- Random Forest: Predicts days until a bin reaches 90% capacity

## Output
- Real-time dashboard showing bin statuses(OK / WARNING / CRITICAL)
- Predictions of "days until full" for each bin
- Visualizations of clustering and fill trends

## Creator
Raksha Rajkumar Kademani




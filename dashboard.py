from flask import Flask, render_template, jsonify
import json

app = Flask(__name__)
analytics = None

try:
    from analytics import PredictiveAnalytics
    analytics = PredictiveAnalytics()
except Exception as e:
    print(f"Warning: Models not loaded - {e}")
    print("Please run: python create_sample_data.py && python train_model.py")

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/api/analytics')
def get_analytics():
    """API endpoint for analytics data"""
    if not analytics:
        return jsonify({'error': 'Models not trained. Run: python create_sample_data.py && python train_model.py'}), 500
    try:
        summary = analytics.get_analytics_summary()
        return jsonify(summary)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predictions')
def get_predictions():
    """API endpoint for predictions"""
    if not analytics:
        return jsonify({'error': 'Models not trained. Run: python create_sample_data.py && python train_model.py'}), 500
    try:
        predictions = analytics.get_predictions()
        return jsonify(predictions)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)
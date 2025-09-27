import matplotlib.pyplot as plt
import numpy as np
from analytics import PredictiveAnalytics

def visualize_predictions():
    """Create graphs showing dustbin predictions"""
    analytics = PredictiveAnalytics()
    
    # Get predictions
    predictions = analytics.get_predictions()
    
    # Extract data for plotting
    bin_ids = [p['bin_id'] for p in predictions]
    fill_levels = [p['current_fill'] for p in predictions]
    days_until_full = [p['days_until_full'] if p['days_until_full'] else 0 for p in predictions]
    statuses = [p['status'] for p in predictions]
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Current Fill Levels
    colors = ['red' if s == 'CRITICAL' else 'orange' if s == 'WARNING' else 'green' for s in statuses]
    bars1 = ax1.bar(bin_ids, fill_levels, color=colors, alpha=0.7)
    ax1.set_title('Current Fill Levels', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Fill Level (%)')
    ax1.set_ylim(0, 100)
    ax1.axhline(y=90, color='red', linestyle='--', alpha=0.5, label='Critical (90%)')
    ax1.axhline(y=70, color='orange', linestyle='--', alpha=0.5, label='Warning (70%)')
    
    # Add value labels on bars
    for bar, fill in zip(bars1, fill_levels):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{fill:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Days Until Full
    bars2 = ax2.bar(bin_ids, days_until_full, color=colors, alpha=0.7)
    ax2.set_title('Predicted Days Until Full', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Days')
    ax2.set_ylim(0, max(days_until_full) * 1.1 if days_until_full else 1)
    
    # Add value labels on bars
    for bar, days in zip(bars2, days_until_full):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{days:.1f}d', ha='center', va='bottom', fontweight='bold')
    
    ax2.grid(True, alpha=0.3)
    
    # Add legend for colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='OK'),
        Patch(facecolor='orange', alpha=0.7, label='WARNING'),
        Patch(facecolor='red', alpha=0.7, label='CRITICAL')
    ]
    ax2.legend(handles=legend_elements)
    
    plt.tight_layout()
    plt.suptitle('🗑️ Smart Dustbin Analytics Dashboard', fontsize=16, fontweight='bold', y=1.02)
    
    # Print summary
    summary = analytics.get_analytics_summary()
    print("\n" + "="*50)
    print("DUSTBIN ANALYTICS SUMMARY")
    print("="*50)
    print(f"Total Bins: {summary['total_bins']}")
    print(f"Critical: {summary['critical_bins']}")
    print(f"Warning: {summary['warning_bins']}")
    print(f"OK: {summary['ok_bins']}")
    print(f"Average Fill: {summary['avg_fill_level']:.1f}%")
    print("="*50)
    
    plt.show()

if __name__ == "__main__":
    try:
        visualize_predictions()
    except Exception as e:
        print(f"Error: {e}")
        print("Please ensure models are trained: python train_model.py")
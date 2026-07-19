import os
import pandas as pd
from pathlib import Path
from pig_agents import FCRPredictAgent, TargetAgePredictAgent

def evaluate_agents_with_validation_set(val_data_path):
    print(f"Loading validation dataset: {val_data_path}")
    df = pd.read_excel(val_data_path)
    
    unique_ids = df['个体号'].unique()
    print(f"Validation set contains {len(unique_ids)} unique individuals.")
    
    demo_ids = unique_ids[:10]
    print(f"\nTesting with first {len(demo_ids)} individuals...\n")
    
    age_agent = TargetAgePredictAgent(target_weight=100)
    fcr_agent = FCRPredictAgent(target_range="40-100kg")
    
    group_config = {'type': 'weight', 'min': 40, 'max': 70}
    
    results = []
    
    for pig_id in demo_ids:
        pig_data = df[df['个体号'] == pig_id].copy()
        pig_data = pig_data.sort_values(by='当前日龄')
        
        pred_age = age_agent._mock_predict(pig_data)
        pred_fcr = fcr_agent._mock_predict(pig_data)
        
        results.append({
            'Pig ID': pig_id,
            'Predicted 100kg Age (days)': round(pred_age, 2) if pred_age else None,
            'Predicted 40-100kg FCR': round(pred_fcr, 4) if pred_fcr else None
        })
        
    results_df = pd.DataFrame(results)
    print("=" * 60)
    print(" Agent Prediction Results (Mock) ")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("=" * 60)
    
    output_dir = Path(__file__).resolve().parent
    out_path = output_dir / 'prediction_demo_results.xlsx'
    results_df.to_excel(out_path, index=False)
    print(f"\nResults saved to: {out_path}")

if __name__ == "__main__":
    # Set your validation data path here
    val_data_path = "val_dataset.xlsx"
    evaluate_agents_with_validation_set(val_data_path)

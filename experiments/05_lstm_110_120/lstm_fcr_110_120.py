import pandas as pd
import os
import numpy as np
from pathlib import Path

def calculate_fcr_for_targets(file_path, target_weights, output_dir):
    print(f"Reading data to compute FCR for higher ranges: {file_path}")
    
    try:
        csv_path = file_path.replace('.xlsx', '.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            print("Loaded via CSV.")
        else:
            df = pd.read_excel(file_path)
            print("Loaded via Excel.")
    except Exception:
        df = pd.read_excel(file_path)
        
    weight_col = '采食时体重kg_校正后' if '采食时体重kg_校正后' in df.columns else '采食时体重kg'
    intake_col = '采食量g_校正后' if '采食量g_校正后' in df.columns else '采食量g'
    id_col = '个体号'
    age_col = '当前日龄'
    
    print(f"Using weight column: {weight_col}")
    print(f"Using intake column: {intake_col}")

    df = df.sort_values(by=[id_col, age_col]).reset_index(drop=True)
    individuals = df[id_col].unique()
    print(f"Found {len(individuals)} individuals for FCR computation...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for target in target_weights:
        print(f"\nComputing 40-{target}kg FCR...")
        
        fcr_results = {}
        fcr_details = []
        
        for ind in individuals:
            ind_data = df[df[id_col] == ind]
            
            start_idx = ind_data[ind_data[weight_col] >= 40].first_valid_index()
            end_idx = ind_data[ind_data[weight_col] >= target].first_valid_index()
            
            if start_idx is not None and end_idx is not None and start_idx < end_idx:
                period_data = ind_data.loc[start_idx:end_idx]
                
                total_intake_g = period_data[intake_col].sum()
                total_intake_kg = total_intake_g / 1000.0
                
                weight_gain_kg = float(target - 40)
                
                fcr = total_intake_kg / weight_gain_kg
                fcr_results[ind] = round(fcr, 4)
                
                fcr_details.append({
                    '个体号': ind,
                    '40kg_start_age': period_data[age_col].iloc[0],
                    f'{target}kg_end_age': period_data[age_col].iloc[-1],
                    'total_intake_kg': round(total_intake_kg, 2),
                    f'FCR_40_{target}kg': round(fcr, 4)
                })
            else:
                fcr_results[ind] = np.nan

        target_df = df.copy()
        target_col_name = f'FCR_40_{target}kg'
        target_df[target_col_name] = target_df[id_col].map(fcr_results)
        
        valid_fcr_count = target_df.groupby(id_col)[target_col_name].first().notna().sum()
        print(f"Successfully computed 40-{target}kg FCR for: {valid_fcr_count} / {len(individuals)}")
        
        out_excel = os.path.join(output_dir, f'汇总12.8_包含FCR_40_{target}kg.xlsx')
        out_csv = os.path.join(output_dir, f'汇总12.8_包含FCR_40_{target}kg.csv')
        
        print(f"Saving {target}kg results...")
        target_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
        target_df.to_excel(out_excel, index=False)
        print(f"Saved: {out_excel}")
        
        if fcr_details:
            details_df = pd.DataFrame(fcr_details)
            details_path = os.path.join(output_dir, f'Individual_FCR_40_{target}kg_summary.xlsx')
            details_df.to_excel(details_path, index=False)
            print(f"Saved individual summary: {details_path}")

if __name__ == "__main__":
    # --- Set the path to your corrected intake data file ---
    # Expected columns: 个体号, 当前日龄, 采食时体重kg (or 采食时体重kg_校正后),
    #                    采食量g_校正后 (or 采食量g), 品种, 性别, 公司
    file_path = "data/汇总12.8_已采食量校正.xlsx"
    output_dir = str(Path(__file__).resolve().parent)
    
    targets = [110, 120]
    calculate_fcr_for_targets(file_path, targets, output_dir)

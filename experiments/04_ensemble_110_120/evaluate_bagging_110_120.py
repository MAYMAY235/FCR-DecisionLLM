import pandas as pd
import numpy as np
import os
import time
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, VotingRegressor, BaggingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings('ignore')

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def filter_and_extract_features(df, group_config, target_col):
    if group_config['type'] == 'age':
        df_filtered = df[(df['当前日龄'] >= group_config['min']) & (df['当前日龄'] <= group_config['max'])].copy()
    else: 
        df_filtered = df[(df['采食时体重kg'] >= group_config['min']) & (df['采食时体重kg'] <= group_config['max'])].copy()
        
    agg_funcs = {
        '当前日龄': ['min', 'max', 'mean', 'count'],
        '采食时体重kg': ['min', 'max', 'mean', 'std'],
        '采食量g': ['mean', 'sum'],
        '品种': 'first',
        '性别': 'first',
        '公司': 'first',
        target_col: 'first'
    }
    
    df_agg = df_filtered.groupby('个体号').agg(agg_funcs)
    df_agg.columns = ['_'.join(col).strip() for col in df_agg.columns.values]
    df_agg = df_agg.rename(columns={f'{target_col}_first': 'target'})
    
    df_agg = df_agg.dropna(subset=['target'])
    df_agg = df_agg.fillna(0)
    
    X = df_agg.drop(columns=['target'])
    y = df_agg['target']
    
    cat_cols = ['品种_first', '性别_first', '公司_first']
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    return X, y

def evaluate_bagging_for_target(data_path, target_col, output_dir):
    print(f"Loading data: {data_path}\nTarget: {target_col}")
    
    try:
        csv_path = data_path.replace('.xlsx', '.csv')
        if os.path.exists(csv_path):
            df_raw = pd.read_csv(csv_path)
            print("Loaded via CSV.")
        else:
            df_raw = pd.read_excel(data_path)
            print("Loaded via Excel.")
    except Exception:
        df_raw = pd.read_excel(data_path)
        print("Loaded via Excel.")
    
    groups = {
        "A1 (Age 70-90)": {'type': 'age', 'min': 70, 'max': 90},
        "A2 (Age 70-100)": {'type': 'age', 'min': 70, 'max': 100},
        "A3 (Age 70-110)": {'type': 'age', 'min': 70, 'max': 110},
        "B1 (Weight 40-60kg)": {'type': 'weight', 'min': 40, 'max': 60},
        "B2 (Weight 40-70kg)": {'type': 'weight', 'min': 40, 'max': 70},
        "B3 (Weight 40-80kg)": {'type': 'weight', 'min': 40, 'max': 80}
    }
    
    all_results = []
    
    for group_name, config in groups.items():
        print(f"\n==========================================")
        print(f"Processing group: {group_name}")
        
        X, y = filter_and_extract_features(df_raw, config, target_col)
        
        if len(X) < 10:
            print(f"Warning: Group {group_name} has too few samples ({len(X)}), skipping.")
            continue
            
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)
            
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        dt_model = DecisionTreeRegressor(random_state=42)
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        et_model = ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        xgb_model = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        cat_model = CatBoostRegressor(iterations=100, random_state=42, verbose=0)
        lgb_model = LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
        bag_model = BaggingRegressor(estimator=DecisionTreeRegressor(), n_estimators=10, random_state=42, n_jobs=-1)
        
        bagging_ensemble = VotingRegressor(
            estimators=[
                ('dt', dt_model),
                ('rf', rf_model),
                ('et', et_model),
                ('xgb', xgb_model),
                ('cat', cat_model),
                ('lgb', lgb_model),
                ('bag', bag_model)
            ],
            weights=[1, 1, 1, 1, 1, 1, 1]
        )
        
        models_to_evaluate = {
            "Decision Tree": dt_model,
            "Random Forest": rf_model,
            "Extra Trees Regressor": et_model,
            "XGBoost Regressor": xgb_model,
            "CatBoost Regressor": cat_model,
            "LightGBM Regressor": lgb_model,
            "Bagging Regressor": bag_model,
            "Bagging Ensemble (All 7 Models)": bagging_ensemble
        }
        
        print("Training and evaluating models...")
        for model_name, model in models_to_evaluate.items():
            start_time = time.time()
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
            
            r2 = r2_score(y_val, y_pred)
            mse = mean_squared_error(y_val, y_pred)
            mae = mean_absolute_error(y_val, y_pred)
            mape = mean_absolute_percentage_error(y_val, y_pred)
            
            all_results.append({
                "Group": group_name,
                "Model": model_name,
                "R2": round(r2, 4),
                "MSE": round(mse, 4),
                "MAE": round(mae, 4),
                "MAPE": round(mape, 4)
            })
            print(f"  - {model_name} done, time: {time.time()-start_time:.2f}s")

    results_df = pd.DataFrame(all_results)
    
    target_weight = target_col.split('_')[-1]
    output_path = os.path.join(output_dir, f'FCR_{target_weight}_ensemble_bagging_comparison.xlsx')
    results_df.to_excel(output_path, index=False)
    
    print(f"\n{target_col} all groups completed! Results saved to: {output_path}")

if __name__ == "__main__":
    output_dir = str(Path(__file__).resolve().parent)
    # --- Set your data directory here ---
    # Data files should be generated by the lstm_fcr_110_120.py script first
    data_dir = "data"
    
    # Evaluate 110kg FCR
    data_110 = os.path.join(data_dir, '汇总12.8_包含FCR_40_110kg.xlsx')
    evaluate_bagging_for_target(data_110, 'FCR_40_110kg', output_dir)
    
    # Evaluate 120kg FCR
    data_120 = os.path.join(data_dir, '汇总12.8_包含FCR_40_120kg.xlsx')
    evaluate_bagging_for_target(data_120, 'FCR_40_120kg', output_dir)

import pandas as pd
import numpy as np
import os
import time
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, 
    ExtraTreesRegressor, 
    BaggingRegressor, 
    AdaBoostRegressor
)
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    LinearRegression, 
    Ridge, 
    ElasticNet, 
    Lasso,
    BayesianRidge
)
import warnings
warnings.filterwarnings('ignore')

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def filter_and_extract_features(df, group_config):
    if group_config['type'] == 'age':
        df_filtered = df[(df['当前日龄'] >= group_config['min']) & (df['当前日龄'] <= group_config['max'])].copy()
    else: # type == 'weight'
        df_filtered = df[(df['采食时体重kg'] >= group_config['min']) & (df['采食时体重kg'] <= group_config['max'])].copy()
        
    agg_funcs = {
        '当前日龄': ['min', 'max', 'mean', 'count'],
        '采食时体重kg': ['min', 'max', 'mean', 'std'],
        '采食量g': ['mean', 'sum'],
        '品种': 'first',
        '性别': 'first',
        '公司': 'first',
        'FCR_40_100kg': 'first'
    }
    
    df_agg = df_filtered.groupby('个体号').agg(agg_funcs)
    df_agg.columns = ['_'.join(col).strip() for col in df_agg.columns.values]
    df_agg = df_agg.rename(columns={'FCR_40_100kg_first': 'target'})
    
    df_agg = df_agg.dropna(subset=['target'])
    df_agg = df_agg.fillna(0)
    
    X = df_agg.drop(columns=['target'])
    y = df_agg['target']
    
    cat_cols = ['品种_first', '性别_first', '公司_first']
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    return X, y

def evaluate_fcr_ml_models(data_path):
    print(f"Loading data...\nDataset: {data_path}")
    df_raw = pd.read_excel(data_path)
    
    groups = {
        "A1 (Age 70-90)": {'type': 'age', 'min': 70, 'max': 90},
        "A2 (Age 70-100)": {'type': 'age', 'min': 70, 'max': 100},
        "A3 (Age 70-110)": {'type': 'age', 'min': 70, 'max': 110},
        "B1 (Weight 40-60kg)": {'type': 'weight', 'min': 40, 'max': 60},
        "B2 (Weight 40-70kg)": {'type': 'weight', 'min': 40, 'max': 70},
        "B3 (Weight 40-80kg)": {'type': 'weight', 'min': 40, 'max': 80}
    }
    
    models = {
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Extra Trees Regressor": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Bagging Regressor (\u5355)": BaggingRegressor(estimator=DecisionTreeRegressor(), n_estimators=10, random_state=42, n_jobs=-1),
        "XGBoost Regressor": XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "CatBoost Regressor": CatBoostRegressor(iterations=100, random_state=42, verbose=0),
        "LightGBM Regressor": LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1),
        "Multi-layer Perceptron": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
        "Polynomial Regression": Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression())]),
        "AdaBoost Regressor": AdaBoostRegressor(n_estimators=100, random_state=42),
        "Bayesian Generalized Linear Regression": BayesianRidge(),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=42),
        "ElasticNet Regression": ElasticNet(random_state=42),
        "Lasso Regression": Lasso(random_state=42)
    }
    
    all_results = []
    
    for group_name, config in groups.items():
        print(f"\n=======================================================")
        print(f"Processing group: {group_name}")
        print(f"=======================================================")
        
        X, y = filter_and_extract_features(df_raw, config)
        
        if len(X) < 10:
            print(f"Warning: Group {group_name} has too few samples ({len(X)}), skipping.")
            continue
            
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)
        
        print(f"Features extracted: train={len(X_train)}, val={len(X_val)}, features={X_train.shape[1]}")
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        for model_name, model in models.items():
            try:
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
            except Exception as e:
                print(f"  Model {model_name} failed: {e}")

    results_df = pd.DataFrame(all_results)
    
    output_dir = str(Path(__file__).resolve().parent)
    output_path = os.path.join(output_dir, '15_ML_models_FCR_comparison.xlsx')
    results_df.to_excel(output_path, index=False)
    print(f"\nAll groups completed! Full results saved to: {output_path}")
    
    for group in groups.keys():
        group_df_for_print = results_df[results_df['Group'] == group].sort_values(by='R2', ascending=False)
        if not group_df_for_print.empty:
            print(f"\n[Group: {group}] Top 3 Models:")
            print(group_df_for_print[['Model', 'R2', 'MSE', 'MAE', 'MAPE']].head(3).to_string(index=False))
            
            group_df_to_save = results_df[results_df['Group'] == group]
            safe_group = group.replace(' ', '').replace('(', '').replace(')', '').replace('-', '_')
            group_out = os.path.join(output_dir, f'Table_{safe_group}_ML_results.xlsx')
            group_df_to_save.to_excel(group_out, index=False)

if __name__ == "__main__":
    # --- Set your data file path here ---
    # Expected columns: 个体号, 当前日龄, 采食时体重kg, 采食量g, 品种, 性别, 公司, FCR_40_100kg
    data_path = "data/汇总12.8_包含FCR_40_100kg.xlsx"
    evaluate_fcr_ml_models(data_path)

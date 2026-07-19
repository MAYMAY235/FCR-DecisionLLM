import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import joblib

# ==========================================
# 1. Model Definition (must match training)
# ==========================================
class PigRNN(nn.Module):
    """
    Generic LSTM model architecture (for age and FCR prediction)
    """
    def __init__(self, input_size, hidden_size, num_layers, num_breeds, num_sexes, num_companies):
        super(PigRNN, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2, bidirectional=True)
        
        self.breed_emb = nn.Embedding(num_breeds, 4)
        self.sex_emb = nn.Embedding(num_sexes, 2)
        self.company_emb = nn.Embedding(num_companies, 4)
        
        fusion_dim = hidden_size * 2 + 4 + 2 + 4
        self.fc = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x, lengths, breed, sex, company):
        packed_x = torch.nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (hn, cn) = self.lstm(packed_x)
        
        fwd = hn[-2]
        bwd = hn[-1]
        rnn_out = torch.cat([fwd, bwd], dim=1) 
        
        b_emb = self.breed_emb(breed)
        s_emb = self.sex_emb(sex)
        c_emb = self.company_emb(company)
        
        combined = torch.cat([rnn_out, b_emb, s_emb, c_emb], dim=1)
        out = self.fc(combined)
        return out.squeeze()

# ==========================================
# 2. Base Agent Class
# ==========================================
class BasePigPredictAgent:
    def __init__(self, model_path=None, scalers=None, mappings=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scalers = scalers
        self.mappings = mappings
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            
    def load_model(self, model_path):
        """Load trained model"""
        raise NotImplementedError("Subclass must implement load_model method")
        
    def preprocess_data(self, df, group_config):
        """Data preprocessing and feature extraction"""
        if group_config['type'] == 'age':
            df_filtered = df[(df['当前日龄'] >= group_config['min']) & (df['当前日龄'] <= group_config['max'])].copy()
        else: 
            df_filtered = df[(df['采食时体重kg'] >= group_config['min']) & (df['采食时体重kg'] <= group_config['max'])].copy()
            
        if len(df_filtered) == 0:
            return None
            
        ages_raw = df_filtered['当前日龄'].values.astype(np.float32)
        weights_raw = df_filtered['采食时体重kg'].values.astype(np.float32)
        intakes_col = '采食量g_校正后' if '采食量g_校正后' in df_filtered.columns else '采食量g'
        intakes_raw = df_filtered[intakes_col].values.astype(np.float32)
        
        age_mean, age_std = self.scalers['age']
        wt_mean, wt_std = self.scalers['weight']
        in_mean, in_std = self.scalers['intake']
        
        ages = (ages_raw - age_mean) / (age_std if age_std > 0 else 1.0)
        weights = (weights_raw - wt_mean) / (wt_std if wt_std > 0 else 1.0)
        intakes = (intakes_raw - in_mean) / (in_std if in_std > 0 else 1.0)
        
        seq = np.stack([ages, weights, intakes], axis=1)
        
        if len(seq) > 60:
            seq = seq[-60:]
            
        breed_idx = self.mappings['breed'].get(df_filtered['品种'].iloc[0], 0)
        sex_idx = self.mappings['sex'].get(df_filtered['性别'].iloc[0], 0)
        company_idx = self.mappings['company'].get(df_filtered['公司'].iloc[0], 0)
        
        return {
            'seq': torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device),
            'length': torch.tensor([len(seq)]).to(self.device),
            'breed': torch.tensor([breed_idx], dtype=torch.long).to(self.device),
            'sex': torch.tensor([sex_idx], dtype=torch.long).to(self.device),
            'company': torch.tensor([company_idx], dtype=torch.long).to(self.device)
        }

    def predict(self, df, group_config):
        """Run prediction"""
        if self.model is None:
            return self._mock_predict(df)
            
        inputs = self.preprocess_data(df, group_config)
        if inputs is None:
            return None
            
        self.model.eval()
        with torch.no_grad():
            output = self.model(
                inputs['seq'], 
                inputs['length'], 
                inputs['breed'], 
                inputs['sex'], 
                inputs['company']
            )
            return output.item()
            
    def _mock_predict(self, df):
        """Mock prediction for demo when no trained model is available"""
        pass

# ==========================================
# 3. Target Age Prediction Agent
# ==========================================
class TargetAgePredictAgent(BasePigPredictAgent):
    def __init__(self, target_weight=100, model_path=None, scalers=None, mappings=None):
        super().__init__(model_path, scalers, mappings)
        self.target_weight = target_weight
        self.agent_name = f"{target_weight}kg Target Age Predictor"
        
    def _mock_predict(self, df):
        last_record = df.iloc[-1]
        current_age = last_record['当前日龄']
        current_weight = last_record['采食时体重kg']
        
        if current_weight <= 0:
            return None
            
        adg = 0.8
        days_needed = (self.target_weight - current_weight) / adg
        return current_age + days_needed

# ==========================================
# 4. FCR Prediction Agent
# ==========================================
class FCRPredictAgent(BasePigPredictAgent):
    def __init__(self, target_range="40-100kg", model_path=None, scalers=None, mappings=None):
        super().__init__(model_path, scalers, mappings)
        self.target_range = target_range
        self.agent_name = f"{target_range} FCR Predictor"
        
    def _mock_predict(self, df):
        np.random.seed(int(df['个体号'].iloc[0][:5].encode('utf-8').hex(), 16) % 10000 if isinstance(df['个体号'].iloc[0], str) else int(df['个体号'].iloc[0]))
        return np.random.uniform(2.2, 2.8)

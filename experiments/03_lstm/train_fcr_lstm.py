import pandas as pd
import numpy as np
import os
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

class FCRDataset(Dataset):
    def __init__(self, df, group_config, breed_map, sex_map, company_map, scalers):
        if group_config['type'] == 'age':
            df_filtered = df[(df['当前日龄'] >= group_config['min']) & (df['当前日龄'] <= group_config['max'])].copy()
        else: 
            df_filtered = df[(df['采食时体重kg'] >= group_config['min']) & (df['采食时体重kg'] <= group_config['max'])].copy()
            
        self.breed_map = breed_map
        self.sex_map = sex_map
        self.company_map = company_map
        self.scalers = scalers
        
        df_filtered = df_filtered.dropna(subset=['FCR_40_100kg'])
        
        self.groups = [g for _, g in df_filtered.groupby('个体号') if len(g) >= 3]
        
    def __len__(self):
        return len(self.groups)
    
    def __getitem__(self, idx):
        group = self.groups[idx]
        group = group.sort_values('当前日龄')
        
        breed_idx = self.breed_map.get(group['品种'].iloc[0], 0)
        sex_idx = self.sex_map.get(group['性别'].iloc[0], 0)
        company_idx = self.company_map.get(group['公司'].iloc[0], 0)
        
        target = group['FCR_40_100kg'].iloc[0]
        
        ages_raw = group['当前日龄'].values.astype(np.float32)
        weights_raw = group['采食时体重kg'].values.astype(np.float32)
        intakes_col = '采食量g_校正后' if '采食量g_校正后' in group.columns else '采食量g'
        intakes_raw = group[intakes_col].values.astype(np.float32)

        age_mean, age_std = self.scalers['age']
        wt_mean, wt_std = self.scalers['weight']
        in_mean, in_std = self.scalers['intake']

        ages = (ages_raw - age_mean) / (age_std if age_std > 0 else 1.0)
        weights = (weights_raw - wt_mean) / (wt_std if wt_std > 0 else 1.0)
        intakes = (intakes_raw - in_mean) / (in_std if in_std > 0 else 1.0)

        seq = np.stack([ages, weights, intakes], axis=1)
        
        if len(seq) > 60:
            seq = seq[-60:]
            
        return torch.tensor(seq, dtype=torch.float32), \
               torch.tensor(breed_idx, dtype=torch.long), \
               torch.tensor(sex_idx, dtype=torch.long), \
               torch.tensor(company_idx, dtype=torch.long), \
               torch.tensor(target, dtype=torch.float32)

def collate_fn(batch):
    seqs, breeds, sexes, companies, targets = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    seqs_padded = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    return seqs_padded, lengths, torch.stack(breeds), torch.stack(sexes), torch.stack(companies), torch.stack(targets)

class FCRRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_breeds, num_sexes, num_companies):
        super(FCRRNN, self).__init__()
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

def evaluate_lstm_fcr(data_path):
    print("Loading raw data...")
    df_raw = pd.read_excel(data_path)
    
    valid_df = df_raw.dropna(subset=['FCR_40_100kg'])
    unique_ids = valid_df['个体号'].unique()
    train_ids, val_ids = train_test_split(unique_ids, test_size=0.3, random_state=42)
    
    df_train = df_raw[df_raw['个体号'].isin(train_ids)].copy()
    df_val = df_raw[df_raw['个体号'].isin(val_ids)].copy()
    
    all_breeds = df_raw['品种'].unique()
    all_sexes = df_raw['性别'].unique()
    all_companies = df_raw['公司'].unique()
    
    breed_map = {b: i for i, b in enumerate(all_breeds)}
    sex_map = {s: i for i, s in enumerate(all_sexes)}
    company_map = {c: i for i, c in enumerate(all_companies)}
    
    age_mean = df_train['当前日龄'].mean()
    age_std = df_train['当前日龄'].std()
    wt_mean = df_train['采食时体重kg'].mean()
    wt_std = df_train['采食时体重kg'].std()
    
    in_col = '采食量g_校正后' if '采食量g_校正后' in df_train.columns else '采食量g'
    in_mean = df_train[in_col].mean()
    in_std = df_train[in_col].std()
        
    scalers = {'age': (age_mean, age_std), 'weight': (wt_mean, wt_std), 'intake': (in_mean, in_std)}
    
    groups = {
        "A1 (Age 70-90)": {'type': 'age', 'min': 70, 'max': 90},
        "A2 (Age 70-100)": {'type': 'age', 'min': 70, 'max': 100},
        "A3 (Age 70-110)": {'type': 'age', 'min': 70, 'max': 110},
        "B1 (Weight 40-60kg)": {'type': 'weight', 'min': 40, 'max': 60},
        "B2 (Weight 40-70kg)": {'type': 'weight', 'min': 40, 'max': 70},
        "B3 (Weight 40-80kg)": {'type': 'weight', 'min': 40, 'max': 80}
    }
    
    all_results = []
    
    BATCH_SIZE = 64
    HIDDEN_SIZE = 64
    NUM_LAYERS = 2
    EPOCHS = 150
    LEARNING_RATE = 0.001
    PATIENCE = 15
    CLIP_NORM = 1.0
    
    for group_name, config in groups.items():
        print(f"\n==========================================")
        print(f"Processing group: {group_name}")
        
        train_dataset = FCRDataset(df_train, config, breed_map, sex_map, company_map, scalers)
        val_dataset = FCRDataset(df_val, config, breed_map, sex_map, company_map, scalers)
        
        if len(train_dataset) == 0 or len(val_dataset) == 0:
            print(f"Warning: Group {group_name} has insufficient data, skipping.")
            continue
            
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
        
        model = FCRRNN(
            input_size=3, 
            hidden_size=HIDDEN_SIZE, 
            num_layers=NUM_LAYERS, 
            num_breeds=len(breed_map), 
            num_sexes=len(sex_map), 
            num_companies=len(company_map)
        ).to(device)
        
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        start_time = time.time()
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0.0
            for seqs, lengths, breeds, sexes, companies, targets in train_loader:
                seqs, lengths, breeds, sexes, companies, targets = \
                    seqs.to(device), lengths.to(device), breeds.to(device), \
                    sexes.to(device), companies.to(device), targets.to(device)
                
                optimizer.zero_grad()
                outputs = model(seqs, lengths, breeds, sexes, companies)
                
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                optimizer.step()
                train_loss += loss.item() * seqs.size(0)
                
            train_loss /= len(train_dataset)
            
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for seqs, lengths, breeds, sexes, companies, targets in val_loader:
                    seqs, lengths, breeds, sexes, companies, targets = \
                        seqs.to(device), lengths.to(device), breeds.to(device), \
                        sexes.to(device), companies.to(device), targets.to(device)
                    outputs = model(seqs, lengths, breeds, sexes, companies)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item() * seqs.size(0)
            val_loss /= len(val_dataset)
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= PATIENCE:
                print(f"    Epoch {epoch+1}: Early stopping (Val Loss: {val_loss:.4f})")
                break
                
        model.load_state_dict(best_model_state)
        model.eval()
        
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for seqs, lengths, breeds, sexes, companies, targets in val_loader:
                seqs, lengths, breeds, sexes, companies, targets = \
                    seqs.to(device), lengths.to(device), breeds.to(device), \
                    sexes.to(device), companies.to(device), targets.to(device)
                outputs = model(seqs, lengths, breeds, sexes, companies)
                all_preds.extend(outputs.cpu().numpy())
                all_labels.extend(targets.cpu().numpy())
                
        r2 = r2_score(all_labels, all_preds)
        mse = mean_squared_error(all_labels, all_preds)
        mae = mean_absolute_error(all_labels, all_preds)
        mape = mean_absolute_percentage_error(all_labels, all_preds)
        
        all_results.append({
            "Group": group_name,
            "Model": "LSTM",
            "R2": round(r2, 4),
            "MSE": round(mse, 4),
            "MAE": round(mae, 4),
            "MAPE": round(mape, 4)
        })
        
        print(f"  Training complete! Time: {time.time()-start_time:.2f}s | Best Val MSE: {best_val_loss:.4f}")
        print(f"  Results: R2={r2:.4f}, MAE={mae:.4f}")

    results_df = pd.DataFrame(all_results)
    save_dir = str(Path(__file__).resolve().parent)
    output_path = os.path.join(save_dir, 'FCR_LSTM_results.xlsx')
    results_df.to_excel(output_path, index=False)
    
    print(f"\nAll LSTM groups completed! Full results saved to: {output_path}")
    print("\nLSTM Summary:")
    print(results_df.to_string(index=False))

if __name__ == "__main__":
    # --- Set your data file path here ---
    # Expected columns: 个体号, 当前日龄, 采食时体重kg, 采食量g (or 采食量g_校正后), 品种, 性别, 公司, FCR_40_100kg
    data_path = "data/汇总12.8_包含FCR_40_100kg.xlsx"
    evaluate_lstm_fcr(data_path)

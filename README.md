# FCR v2

**Pig Feed Conversion Ratio (FCR) prediction using ensemble learning, LSTM, and LLM-powered decision agent.**

Predicts the FCR of individual pigs over the 40–100 kg (optionally 40–110/120 kg) growth period from historical feeding records. Combines 15 machine learning models, heterogeneous ensemble (VotingRegressor with 7 base models), and bidirectional LSTM with self-attention across six coverage windows. Includes a Streamlit web agent with DeepSeek LLM-powered decision assistant for production guidance.

## Project Structure

```
├── README.md
├── pyproject.toml / requirements.txt / environment.yml
├── .gitignore / .local.env.example
├── Start_FCR_Agent.bat              # Windows one-click launcher
│
├── src/fcr_agent/                   # Core agent package
│   ├── __init__.py
│   ├── app.py                       # Streamlit web UI
│   ├── pig_agents.py                # LSTM model + prediction agents
│   └── test_agents.py               # CLI test script
│
├── artifacts/                       # Pretrained model weights (placeholder)
│
├── experiments/                     # Research evaluation scripts
│   ├── 01_ml_evaluation/            # 15 ML models on 6 windows (100kg)
│   ├── 02_ensemble_bagging/         # Ensemble bagging (100kg)
│   ├── 03_lstm/                     # Bidirectional LSTM (100kg)
│   ├── 04_ensemble_110_120/         # Ensemble (110kg & 120kg)
│   └── 05_lstm_110_120/             # FCR calculation for 110/120kg targets
│
└── .streamlit/config.toml           # Streamlit configuration
```

## Quick Start

### Prerequisites
- Python 3.10 or later

### Install
```bash
pip install -r requirements.txt
# or: pip install -e .
```

### Launch Web Agent
```bash
cd src/fcr_agent
streamlit run app.py --server.headless true
# Open http://localhost:8501
```
Or double-click `Start_FCR_Agent.bat` on Windows.

### Testing via CLI
```bash
cd src/fcr_agent
python test_agents.py
```

## Input Format

| Column | Description |
|--------|-------------|
| 个体号 | Unique pig identifier |
| 当前日龄 | Current age (days) |
| 采食时体重kg | Body weight at feeding (kg) |
| 采食量g | Feed intake (g) |
| 品种 | Breed code |
| 性别 | Male/Female |
| 公司 | Company code |
| FCR_40_100kg | (Optional) Ground-truth FCR for evaluation |

At least 3 records per pig recommended.

## Models

- **15 Single ML Models**: Decision Tree, Random Forest, Extra Trees, Bagging, XGBoost, CatBoost, LightGBM, MLP, Polynomial Regression, AdaBoost, Bayesian Ridge, Linear Regression, Ridge, ElasticNet, Lasso
- **Heterogeneous Ensemble**: VotingRegressor (DT + RF + ExtraTrees + XGBoost + CatBoost + LightGBM + Bagging), aggregated statistical features per coverage window
- **LSTM**: Bidirectional 2-layer LSTM, embedding layers (breed/sex/company), residual FC head, AdamW optimizer with ReduceLROnPlateau scheduler
- **Coverage Windows**: A1/A2/A3 (age 70–90/100/110d), B1/B2/B3 (weight 40–60/70/80kg)

## Experiment Scripts

| Script | Target | Models | Windows |
|--------|--------|--------|---------|
| `01_ml_evaluation/` | 100kg FCR | 15 models | All 6 |
| `02_ensemble_bagging/` | 100kg FCR | Bagging (7 models) vs components | All 6 |
| `03_lstm/` | 100kg FCR | Bidirectional LSTM | All 6 |
| `04_ensemble_110_120/` | 110/120kg FCR | Bagging (7 models) | All 6 |
| `05_lstm_110_120/` | 110/120kg FCR | FCR computation from corrected intake | — |

Each script saves results to its own directory. Set your data path at the bottom of each script before running.

## Optional: AI Interpretation (DeepSeek)

The web interface includes an LLM-powered decision dialog. To enable it:

1. Copy `.local.env.example` to `.local.env`:
   ```bash
   cp .local.env.example .local.env
   ```
2. Fill in your DeepSeek API key:
   ```
   DEEPSEEK_API_KEY=sk-your-actual-key
   ```
3. Or set as environment variable before launching.

Basic FCR prediction works without an API key.

## License

MIT

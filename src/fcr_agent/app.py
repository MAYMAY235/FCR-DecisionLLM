import streamlit as st
import pandas as pd
import os
import io
from openai import OpenAI
from pig_agents import FCRPredictAgent

# --- Page Global Config ---
st.set_page_config(
    page_title="Pig FCR Prediction Agent",
    page_icon="\U0001F437",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #2E86C1;
        font-family: 'Microsoft YaHei', sans-serif;
        font-weight: bold;
        margin-bottom: 30px;
    }
    div[data-testid="metric-container"] {
        background-color: #F8F9F9;
        border: 1px solid #D6EAF8;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    .sidebar-header {
        font-size: 18px;
        font-weight: bold;
        color: #2874A6;
        margin-top: 10px;
        margin-bottom: 10px;
    }
    .dataframe {
        margin: auto;
    }
    .stAlert {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# --- Init API Client ---
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key")
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

# --- Cache conversion func for Excel download ---
@st.cache_data
def convert_df_to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Prediction Results')
    return output.getvalue()

# --- Session State Init ---
if 'df_val' not in st.session_state:
    st.session_state.df_val = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "\U0001F44B Hello! I am an expert in animal husbandry data analysis. Please upload your data on the left to run FCR predictions, and then we can discuss the results."}
    ]

# ==========================================
# Sidebar: Control Panel
# ==========================================
with st.sidebar:
    st.markdown('<div class="sidebar-header">\U0001F6E0\uFE0F System Control Panel</div>', unsafe_allow_html=True)
    
    st.markdown("### \U0001F310 App Access Address")
    st.markdown("""
    <div style="background-color: #e8f5e8; padding: 12px; border-radius: 8px; border: 1px solid #4CAF50;">
        <p style="margin: 0; font-weight: bold; color: #2E7D32;">\U0001F4F1 Web Access Link:</p>
        <p style="margin: 8px 0; font-family: monospace; color: #1565C0;">
            http://localhost:8501
        </p>
        <p style="margin: 0; font-size: 12px; color: #666;">
            \u26A1 Copy this link and open in browser
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.write("Please complete data upload and model inference in order.")
    
    st.markdown("### 1. Data Source Import")
    uploaded_file = st.file_uploader("\U0001F4C2 Select Validation Set File (Excel)", type=['xlsx', 'xls'])
    
    if uploaded_file is not None:
        try:
            progress_text = "Reading file structure..."
            my_bar = st.progress(0, text=progress_text)
            
            @st.cache_data(show_spinner=False)
            def load_data(file):
                return pd.read_excel(file)
            
            my_bar.progress(30, text="Upload successful, parsing Excel data...")
            df = load_data(uploaded_file)
            
            my_bar.progress(80, text="Parsing complete, mounting data to agent...")
            st.session_state.df_val = df
            
            my_bar.progress(100, text="Ready!")
            
            if '个体号' in df.columns:
                st.success(f"\u2705 Parsing successful! Detected {df['个体号'].nunique()} independent samples.")
            else:
                st.success(f"\u2705 Parsing successful! Detected {len(df)} records.")
                st.warning("\u26A0\uFE0F Warning: '个体号' (Pig ID) column not found, please ensure correct data format.")
            
        except Exception as e:
            st.error(f"File reading failed, please check file format or content: {e}")
            st.error("Detailed error: " + str(e))
    else:
        st.session_state.df_val = None
        st.session_state.predictions = None
        st.info("\U0001F4A1 Please drag and drop the Excel file here, or click to browse and upload.")
    
    st.markdown("---")
    st.markdown("### 2. Agent Inference")
    
    pred_limit = st.slider("Select Number of Samples to Predict", min_value=10, max_value=200, value=50, step=10)
    
    if st.button("\U0001F680 Start FCR Prediction Analysis", use_container_width=True, type="primary"):
        if st.session_state.df_val is None:
            st.error("Please import data first!")
        else:
            with st.spinner("\U0001F916 Agent is reasoning at full speed..."):
                df = st.session_state.df_val
                if '个体号' in df.columns:
                    unique_ids = df['个体号'].unique()
                else:
                    unique_ids = range(len(df))
                demo_ids = unique_ids[:pred_limit] 
                
                fcr_agent = FCRPredictAgent(target_range="40-100kg")
                
                progress_bar = st.progress(0)
                results = []
                
                for i, pig_id in enumerate(demo_ids):
                    if '个体号' in df.columns:
                        pig_data = df[df['个体号'] == pig_id].copy().sort_values(by='当前日龄')
                    else:
                        pig_data = df.iloc[[pig_id]].copy()
                        
                    pred_fcr = fcr_agent._mock_predict(pig_data)
                    
                    results.append({
                        'Pig ID': pig_id,
                        'Predicted 40-100kg FCR': round(pred_fcr, 4) if pred_fcr else None
                    })
                    
                    progress_bar.progress((i + 1) / len(demo_ids))
                
                st.session_state.predictions = pd.DataFrame(results)
                st.success("\u2728 Prediction task completed!")

# ==========================================
# Main UI: Display and Interaction
# ==========================================
st.markdown('<h1 class="main-title">\U0001F437 Pig FCR Prediction & Decision Agent</h1>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["\U0001F4CA Data Dashboard & Download", "\U0001F4AC Expert Decision Dialog"])

with tab1:
    if st.session_state.predictions is not None:
        st.subheader("Core Metrics Overview")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Samples Analyzed", f"{len(st.session_state.predictions)} pigs")
        with col2:
            avg_fcr = st.session_state.predictions['Predicted 40-100kg FCR'].mean()
            st.metric("Avg Expected FCR", f"{avg_fcr:.3f}")
            
        st.markdown("---")
        
        col_table, col_download = st.columns([3, 1])
        with col_table:
            st.subheader("Prediction Details")
            st.dataframe(
                st.session_state.predictions, 
                use_container_width=True,
                height=400
            )
            
        with col_download:
            st.subheader("Data Export")
            st.write("Export the prediction results to an Excel file.")
            
            excel_data = convert_df_to_excel(st.session_state.predictions)
            st.download_button(
                label="\U0001F4E5 Download Prediction Results (Excel)",
                data=excel_data,
                file_name="Pig_FCR_Prediction_Summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True
            )
    else:
        st.info("\U0001F4A1 System is ready. Please import your validation data in the left sidebar and click the start button.")
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px; background: linear-gradient(135deg, #e8f4f8 0%, #f0f8e8 100%); border-radius: 16px; margin-top: 20px;">
            <h2 style="color: #2E86C1; font-family: Arial, sans-serif;">\U0001F437 Pig FCR Prediction & Decision Agent</h2>
            <p style="color: #666; font-size: 16px; max-width: 600px; margin: 20px auto;">
                This agent uses machine learning to predict the Feed Conversion Ratio (FCR) for pigs in the 40\u2013100 kg weight range.
            </p>
            <div style="display: flex; justify-content: center; gap: 40px; margin-top: 30px; flex-wrap: wrap;">
                <div style="text-align: center;">
                    <div style="font-size: 36px;">\U0001F4C2</div>
                    <p style="color: #333; font-weight: bold;">1. Upload Data</p>
                    <p style="color: #888; font-size: 13px;">Import Excel with pig records</p>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 36px;">\U0001F680</div>
                    <p style="color: #333; font-weight: bold;">2. Run Prediction</p>
                    <p style="color: #888; font-size: 13px;">Click button in sidebar</p>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 36px;">\U0001F4AC</div>
                    <p style="color: #333; font-weight: bold;">3. Chat with Expert</p>
                    <p style="color: #888; font-size: 13px;">Discuss results with AI</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.subheader("LLM Decision Analysis Assistant")
    st.caption("Powered by DeepSeek engine, provides production guidance based on the current batch's prediction data.")
    
    chat_container = st.container(height=500)
    
    with chat_container:
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])

    if prompt := st.chat_input("You can ask: 'Help me summarize the FCR performance of this batch' or 'What could be the reasons for the high FCR?'"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            st.chat_message("user").write(prompt)
        
        system_prompt = """You are a professional animal husbandry data analysis expert and agent. Your task is to answer user questions about pig FCR prediction data.
Your expertise lies in analyzing the performance of 40-100kg FCR, and providing corresponding feeding and management advice.
Please keep your answers professional, objective, and well-organized. Please answer in English.
"""
        if st.session_state.predictions is not None:
            data_summary = st.session_state.predictions.describe().to_string()
            system_prompt += f"\n[Current Batch Data Summary]\n{data_summary}\n\nPlease answer the user's questions based on the summary data above. Do not fabricate data, provide trend analysis and production guidance."
        else:
            system_prompt += "\nNote: The user has not imported data for prediction yet. Please remind the user to complete the prediction operation first."

        api_messages = [{"role": "system", "content": system_prompt}]
        for msg in st.session_state.messages[-5:]:
            api_messages.append({"role": msg["role"], "content": msg["content"]})

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Expert is analyzing data..."):
                    try:
                        response = client.chat.completions.create(
                            model="deepseek-chat",
                            messages=api_messages,
                            stream=False
                        )
                        reply = response.choices[0].message.content
                        st.write(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    except Exception as e:
                        st.error(f"LLM service is temporarily unavailable, please check your network or API Key. Error details: {e}")
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from logic import (
    preprocess_dataset,
    evaluate_models,
    create_comparison_table,
    predict_marks,
    plot_histogram,
    plot_boxplot,
    plot_correlation_heatmap
)

st.set_page_config(
    page_title="Student Marks AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
    <style>
    .stApp {
        background-color: #2E2B2B;
    }
    
    /* Sidebar Background - Darker Coffee Color */
    [data-testid="stSidebar"] {
        background-color: #1E1B1B;
    }
    
    /* Headers (H1, H2, H3) - Gold/Orange Text */
    h1, h2, h3 {
        color: #E67E22 !important;
        font-family: 'Helvetica Neue', sans-serif;
    }
    
    /* Standard Text - Off-white */
    p, label, .stMarkdown {
        color: #FDFEFE !important;
    }
    
    /* Buttons - Burnt Orange */
    .stButton>button {
        background-color: #D35400;
        color: white;
        border-radius: 8px;
        height: 3em;
        width: 100%;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #E67E22;
        color: white;
    }
    
    /* Input Fields */
    .stTextInput>div>div>input, .stNumberInput>div>div>input {
        background-color: #423E3E;
        color: white;
        border-radius: 5px;
    }

    /* Metric Card Custom Styling */
    .metric-card {
        background-color: #423E3E;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        border: 1px solid #D35400;
    }
    .metric-card h3 {
        color: #FDFEFE !important;
        margin-bottom: 0;
    }
    .metric-card h1 {
        color: #E67E22 !important;
        font-size: 3em;
        margin-top: 0;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# MAIN APP EXECUTION
# ==========================================
def main():
    st.title("🎓 Student Marks Analysis & Prediction")
    st.markdown("### AI-Powered Academic Performance Insights")
    st.write("---")

    # Load Data
    df = preprocess_dataset("marks_dataset.xlsx")
    
    if df.empty:
        st.warning("Please upload 'marks_dataset.xlsx' to the directory.")
        return

    # Create Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Exploratory Analysis", "🤖 Prediction Model", "📈 Model Comparison"])

    # ------------------ TAB 1: EDA ------------------
    with tab1:
        st.subheader("Exploratory Data Analysis")
        col1, col2 = st.columns([1, 3])
        
        with col1:
            st.markdown("**Visualization Settings**")
            eda_choice = st.radio("Choose Plot Type:", ["Histogram", "Boxplot", "Correlation Heatmap"])
            cols = ['Assignments', 'Quizzes', 'Mid1', 'Mid2', 'Final']
            selected_col = st.selectbox("Select Variable:", cols) if eda_choice != "Correlation Heatmap" else None

        with col2:
            if eda_choice == "Histogram":
                fig = plot_histogram(df, selected_col)
                st.pyplot(fig)
            elif eda_choice == "Boxplot":
                fig = plot_boxplot(df, selected_col)
                st.pyplot(fig)
            elif eda_choice == "Correlation Heatmap":
                fig = plot_correlation_heatmap(df)
                st.pyplot(fig)

    # ------------------ TAB 2: PREDICTION ------------------
    with tab2:
        st.subheader("Predict Future Marks")
        col_settings, col_inputs = st.columns([1, 2])

        with col_settings:
            st.info("Configure your prediction target.")
            pred_choice = st.selectbox("Target Variable:", ["Mid1", "Mid2", "Final"])
            
            if pred_choice == "Mid1":
                features = ['Assignments','Quizzes']
            elif pred_choice == "Mid2":
                features = ['Assignments','Quizzes','Mid1']
            else:
                features = ['Assignments','Quizzes','Mid1','Mid2']
            
            X, y = df[features], df[pred_choice]
            results, models = evaluate_models(X, y, poly_degree=2, bootstrap=False)
            selected_model = st.selectbox("Choose Model:", list(models.keys()))

        with col_inputs:
            st.markdown(f"**Enter Student Marks for {pred_choice} Prediction**")
            input_cols = st.columns(2)
            user_input = {}
            
            for i, feat in enumerate(features):
                with input_cols[i % 2]:
                    max_val = 15.0 if feat in ["Assignments", "Mid1", "Mid2"] else 10.0
                    user_input[feat] = st.number_input(f"{feat} (Max {max_val})", 0.0, max_val, 0.0)

            if st.button("🚀 Predict Score"):
                input_df = pd.DataFrame([user_input])
                model_info = models[selected_model]
                pred = predict_marks(model_info, input_df)
                
                st.markdown("---")
                st.markdown(f"<div class='metric-card'><h3>Predicted {pred_choice} Score</h3><h1>{pred[0]:.2f}</h1></div>", unsafe_allow_html=True)

    # ------------------ TAB 3: COMPARISON ------------------
    with tab3:
        st.subheader("Model Performance Comparison")
        target_choice = st.selectbox("Select Target for Comparison:", ["Mid1", "Mid2", "Final"], key="comp_target")

        if target_choice == "Mid1":
            X, y = df[['Assignments','Quizzes']], df['Mid1']
        elif target_choice == "Mid2":
            X, y = df[['Assignments','Quizzes','Mid1']], df['Mid2']
        else:
            X, y = df[['Assignments','Quizzes','Mid1','Mid2']], df['Final']

        results, models = evaluate_models(X, y, poly_degree=2)
        
        # Style the dataframe for dark mode
        st.dataframe(create_comparison_table(results), use_container_width=True)

        # Train vs Test R2 Graph
        train_r2 = [v['Train_R2'] for v in results.values()]
        test_r2 = [v['R2'] for v in results.values()]
        model_names = list(results.keys())

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(model_names))
        width = 0.35
        
        # Using Orange and Dark Red for bars
        ax.bar(x - width/2, train_r2, width, label='Train R²', color='#D35400')
        ax.bar(x + width/2, test_r2, width, label='Test R²', color='#A04000')
        
        ax.set_ylabel('R² Score', color='white')
        ax.set_title(f'Model Accuracy (Train vs Test) for {target_choice}', color='white')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, color='white')
        ax.tick_params(colors='white')
        ax.legend()
        
        # Transparent background for the plot
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        
        st.pyplot(fig)

if __name__ == "__main__":
    main()
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from scipy.stats import norm 

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Student Success AI", page_icon="🎓", layout="wide")

# --- LOAD MODELS (WITH CACHING) ---
@st.cache_resource
def load_data():
    try:
        model_lr = joblib.load('counselor_model_lr.pkl')
        model_rf = joblib.load('counselor_model_rf.pkl')
        rmse = joblib.load('model_rmse.pkl')
        return model_lr, model_rf, rmse
    except:
        return None, None, 5.0 

model_lr, model_rf, rmse = load_data()

if model_lr is None or model_rf is None:
    st.error("⚠️ Models not found. Please run the 'Hybrid' train_model.py script first!")
    st.stop()

# --- HEADER ---
st.markdown("""
    <div style='text-align: center;'>
        <h1>🎓 Intelligent Academic Counselor</h1>
        <p style='font-size: 1.2rem;'>Configure your habits below to predict and optimize your performance.</p>
    </div>
    <hr>
""", unsafe_allow_html=True)

# --- SECTION 1: CONFIGURATION & INPUTS (FULL WIDTH) ---
st.subheader("⚙️ Simulation Settings")

# Model Selector
model_choice = st.radio("Prediction Model:", ["Random Forest (High Accuracy)", "Linear Regression (Simple)"], horizontal=True)

if "Random" in model_choice:
    active_model = model_rf
    st.caption("ℹ️ **Active:** Random Forest (Best for complex patterns).")
else:
    active_model = model_lr
    st.caption("ℹ️ **Active:** Linear Regression (Best for clear explanations).")

st.write("")

# INPUT FORM (Organized into 3 Columns)
with st.form("input_form"):
    st.subheader("📝 Your Daily Habits")
    
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.markdown("##### 📚 Study Routine")
        study_hours = st.slider("Daily Study Hours", 0, 12, 4)
        attendance = st.slider("Class Attendance (%)", 0, 100, 75)
        study_method = st.radio("Study Method", ["Self Study", "Online/Lectures"])

    with c2:
        st.markdown("##### 🌙 Lifestyle")
        sleep_hours = st.slider("Daily Sleep Hours", 0, 12, 7)
        sleep_quality = st.select_slider("Sleep Quality", options=["Poor", "Average", "Good"], value="Average")
        internet_access = st.selectbox("Internet Access?", ["Yes", "No"])

    with c3:
        st.markdown("##### 📱 Distractions")
        instagram_hours = st.slider("Instagram/Gaming Hours", 0, 10, 2)
        st.write("") 
        st.write("") 
        submitted = st.form_submit_button("🚀 Generate Analysis", type="primary", use_container_width=True)

# Data Preparation
quality_map = {"Poor": 0, "Average": 1, "Good": 2}
access_map = {"Yes": 1, "No": 0}
method_val = 1 if study_method == "Self Study" else 0

input_data = pd.DataFrame({
    'study_hours': [study_hours],
    'class_attendance': [attendance],
    'sleep_hours': [sleep_hours],
    'sleep_quality_num': [quality_map[sleep_quality]],
    'internet_access_num': [access_map[internet_access]],
    'self_study_mode': [method_val],
    'instagram_hours': [instagram_hours] 
})

# --- SECTION 2: RESULTS (APPEARS BELOW) ---
if submitted:
    st.divider()
    
    # Prediction
    prediction = active_model.predict(input_data)[0]
    final_score = max(0, min(100, prediction))
    
    # --- ROW 1: SCORE & VISUALS ---
    r1_col1, r1_col2 = st.columns(2)
    
    with r1_col1:
        # Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = final_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"Predicted Score ({'RF' if 'Random' in model_choice else 'LR'})", 'font': {'size': 20}},
            gauge = {
                'axis': {'range': [0, 100]},
                'bar': {'color': "#4CAF50" if final_score >= 75 else "#FFC107" if final_score >= 50 else "#F44336"},
                'bgcolor': "white",
            }
        ))
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Confidence Text
        lower = max(0, final_score - 1.96 * rmse)
        upper = min(100, final_score + 1.96 * rmse)
        st.info(f"📊 **Statistical Confidence:** There is a 95% probability your actual score will fall between **{lower:.1f}** and **{upper:.1f}**.")

    with r1_col2:
        # Radar Chart
        categories = ['Study Volume', 'Attendance', 'Sleep Volume', 'Social Media']
        values = [(study_hours/12)*100, attendance, (sleep_hours/9)*100, (instagram_hours/10)*100]
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=values, theta=categories, fill='toself', name='Habits'))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])), 
            showlegend=False, 
            title={'text': "Habit Balance", 'font': {'size': 20}},
            height=350
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # --- ROW 2: EXPLAINABILITY (FULL WIDTH) ---
    st.write("")
    st.subheader("🔍 What drives this score?")
    
    coefs = model_lr.coef_[0] if len(model_lr.coef_.shape) > 1 else model_lr.coef_
    feature_names = input_data.columns.str.replace("_", " ").str.title().tolist()
    
    importance_df = pd.DataFrame({'Habit': feature_names, 'Impact': coefs})
    total_imp = importance_df['Impact'].abs().sum()
    importance_df['Impact'] = (importance_df['Impact'] / total_imp) * 100
    importance_df = importance_df.sort_values(by='Impact', ascending=True)

    fig_imp = px.bar(
        importance_df, x='Impact', y='Habit', orientation='h', 
        text_auto='.1f', color='Impact', color_continuous_scale='RdYlGn'
    )
    fig_imp.update_traces(texttemplate='%{x:.1f}%', textposition='outside')
    fig_imp.update_layout(xaxis_title="Relative Influence (%)", yaxis_title=None, height=350)
    st.plotly_chart(fig_imp, use_container_width=True)

    # --- ROW 3: INSIGHTS (SIDE BY SIDE) ---
    st.divider()
    r3_col1, r3_col2 = st.columns(2)
    
    with r3_col1:
        st.subheader("📉 Root Cause Analysis")
        st.caption("Top factors dragging your score down:")
        
        ideals = {'study_hours': 12, 'class_attendance': 100, 'sleep_hours': 9, 'sleep_quality_num': 2, 'internet_access_num': 1, 'self_study_mode': 1, 'instagram_hours': 0}
        names = {'study_hours': 'Study Hours', 'class_attendance': 'Attendance', 'sleep_hours': 'Sleep Time', 'sleep_quality_num': 'Sleep Quality', 'internet_access_num': 'Internet', 'self_study_mode': 'Study Method', 'instagram_hours': 'Instagram Usage'}
        feature_cols = list(input_data.columns)
        
        causes = []
        for i, col in enumerate(feature_cols):
            val = input_data[col].values[0]
            weight = coefs[i]
            if weight > 0:
                lost = (ideals[col] - val) * weight
                if lost > 1.5: causes.append((f"Low {names[col]}", -lost))
            else:
                lost = val * abs(weight)
                if lost > 1.5: causes.append((f"High {names[col]}", -lost))
        causes.sort(key=lambda x: x[1])

        if not causes:
            st.success("🎉 Operating at peak efficiency!")
        else:
            for name, impact in causes[:3]:
                st.metric(label=name, value=f"{impact:.1f} marks", delta_color="inverse")

    with r3_col2:
        st.subheader("🤖 Personalized Advice")
        st.caption("Smart steps to improve:")
        
        improvements = []
        # Sim A: Study +2
        if study_hours < 10:
            temp = input_data.copy()
            temp['study_hours'] += 2
            temp['instagram_hours'] = max(0, instagram_hours - 2)
            gain = active_model.predict(temp)[0] - prediction
            if gain > 1: improvements.append(f"📚 **Big Win:** Study +2 hrs (and cut Insta) = **+{gain:.1f}%** score.")
            
        # Sim B: Cut Insta
        if instagram_hours > 0:
            temp = input_data.copy()
            temp['instagram_hours'] = 0
            gain = active_model.predict(temp)[0] - prediction
            if gain > 2: improvements.append(f"📱 **Distraction Killer:** Delete Insta/Gaming = **+{gain:.1f}%** score.")

        if improvements:
            for tip in improvements: st.info(tip)
        else:
            st.balloons()
            st.success("You are already optimized! Keep it up.")
            
    # --- OPTIONAL: STATISTICAL DETAILS EXPANDER ---
    with st.expander("📉 View Statistical Confidence Curve"):
        temp_score = final_score
        x_axis = np.linspace(temp_score - 15, temp_score + 15, 100)
        y_axis = norm.pdf(x_axis, temp_score, rmse)
        fig_conf = go.Figure()
        fig_conf.add_trace(go.Scatter(x=x_axis, y=y_axis, fill='tozeroy', mode='lines', line=dict(color='#00CC96', width=2)))
        fig_conf.add_vline(x=temp_score, line_width=2, line_dash="dash", line_color="white")
        
        # CHANGED: Reduced height to 150 and added tight margins
        fig_conf.update_layout(
            title="Normal Distribution of Prediction", 
            xaxis_title="Score Range", 
            yaxis_visible=False, 
            height=150, 
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_conf, use_container_width=True)

else:
    # --- DEFAULT STATE ---
    st.info("👆 Configure your habits above and click **'Generate Analysis'** to start.")
    st.markdown("""
        <div style="text-align: center; color: gray; margin-top: 50px;">
            <h3>Waiting for input...</h3>
        </div>
    """, unsafe_allow_html=True)
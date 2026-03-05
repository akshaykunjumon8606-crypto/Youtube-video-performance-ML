import streamlit as st
import numpy as np
import joblib
st.set_page_config(page_title="YouTube ML Dashboard", layout="wide")
st.markdown("""
<style>
body { 
    background-color: #0e1117; 
    color: white; 
}
.glow-card {
    background: #161b22;
    padding: 20px;
    border-radius: 20px;
    box-shadow: 0 0 20px #8000ff;  /* Purple glow */
    margin-bottom: 20px;
}
h1,h2,h3 { 
    text-align: center; 
    color: #8000ff; 
}
.logo-title {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 10px;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="logo-title">
    <h1>📺 YouTube ML Dashboard</h1>
</div>
""", unsafe_allow_html=True)
st.sidebar.header("🎯 Video Inputs")
video_duration = st.sidebar.number_input("Video Duration (sec)", 10, 10000, 100)
tags_count = st.sidebar.number_input("Tags Count", 0, 1000, 5)
resolution_input = st.sidebar.selectbox("Resolution", [480, 720, 1080, 4])
creator_subscribers = st.sidebar.number_input("Creator Subscribers", 0, 1000000, 1000)
watch_time = st.sidebar.number_input("Watch Time", 0.0, 100000.0, 100.0)
engagement_rate = st.sidebar.number_input("Engagement Rate (%)", 0.0, 100.0, 5.0)
category = st.sidebar.selectbox("Category", 
                                ["Gaming","Tech","Vlog","Music","Education","Comedy","Sports"])
upload_day = st.sidebar.selectbox("Upload Day",
                                  ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
day_part = st.sidebar.selectbox("Upload Time",
                                ["Morning","Afternoon","Evening","Night"])
title_length = st.sidebar.number_input("Title Length", 1, 300, 50)
description_length = st.sidebar.number_input("Description Length", 1, 5000, 100)
estimated_views = st.sidebar.number_input("Estimated Views", 0, 1000000, 1000)
likes = st.sidebar.number_input("Likes", 0, 1000000, 100)
comments = st.sidebar.number_input("Comments", 0, 100000, 10)
shares = st.sidebar.number_input("Shares", 0, 100000, 5)
if resolution_input == 4:
    resolution = 1440  
else:
    resolution = resolution_input
if st.sidebar.button("🚀 Predict"):
    try:
        if "knn" not in st.session_state:
            st.session_state.knn = joblib.load("knn_viral_model.pkl")
        if "rf_eng" not in st.session_state:
            st.session_state.rf_eng = joblib.load("random_engagement_model.pkl")
        if "rf_age" not in st.session_state:
            st.session_state.rf_age = joblib.load("random_forest_age_model.pkl")  
        knn = st.session_state.knn
        rf_eng = st.session_state.rf_eng
        rf_age = st.session_state.rf_age
    except Exception as e:
        st.error(f"Model load failed: {e}")
        st.stop()
    category_map = {"Gaming":0,"Tech":1,"Vlog":2,"Music":3,"Education":4,"Comedy":5,"Sports":6}
    upload_day_map = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
    day_part_map = {"Morning":0,"Afternoon":1,"Evening":2,"Night":3}
    cat = category_map[category]
    day = upload_day_map[upload_day]
    part = day_part_map[day_part]
    knn_features = np.array([[cat, day, tags_count, video_duration, float(resolution),
                               creator_subscribers, watch_time, engagement_rate,
                               part, 25, 120]])
    rf_eng_features = np.array([[title_length, description_length, cat, day, tags_count,
                                 video_duration, float(resolution), creator_subscribers,
                                 watch_time, estimated_views, likes, comments, shares,
                                 25, engagement_rate, part, 25]])
    rf_age_features = np.zeros((1, rf_age.n_features_in_))  
    rf_age_features[0][0] = video_duration
    rf_age_features[0][1] = tags_count
    rf_age_features[0][2] = float(resolution)
    rf_age_features[0][3] = cat
    rf_age_features[0][4] = day
    rf_age_features[0][5] = part
    try:
        viral_pred = knn.predict(knn_features)[0]
        engagement_pred = rf_eng.predict(rf_eng_features)[0]
        age_pred_group = rf_age.predict(rf_age_features)[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='glow-card'><h3>📈 Viral Prediction</h3>", unsafe_allow_html=True)
        if viral_pred == 1:
            st.success("✅ This video can go VIRAL!")
        else:
            st.warning("❌ This video may NOT go viral.")
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='glow-card'><h3>⏱ Engagement Time</h3>", unsafe_allow_html=True)
        st.info(f"Predicted Engagement Time: {int(engagement_pred)} sec")
        st.markdown("</div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='glow-card'><h3>👥 Audience Age</h3>", unsafe_allow_html=True)
        st.success(f"Predicted Audience Age Group: {age_pred_group}")
        st.markdown("</div>", unsafe_allow_html=True)





    
    
    








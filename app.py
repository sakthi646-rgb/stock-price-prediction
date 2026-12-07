"""Main Streamlit Community Cloud entrypoint for Stock Price Prediction Using RNN."""

from __future__ import annotations

import streamlit as st

from config import APP_ICON, APP_TITLE
from utils.ui import init_session_state, inject_custom_css, render_sidebar_controls

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
init_session_state()
render_sidebar_controls()

pages = [
    st.Page("pages/1_Overview.py", title="Overview Dashboard", icon=":material/monitoring:", default=True),
    st.Page("pages/2_Stock_Explorer.py", title="Stock Market Explorer", icon=":material/travel_explore:"),
    st.Page("pages/3_Historical_Analysis.py", title="Historical Stock Analysis", icon=":material/candlestick_chart:"),
    st.Page("pages/4_RNN_Training.py", title="RNN Model Training", icon=":material/neurology:"),
    st.Page("pages/5_Prediction.py", title="Stock Price Prediction", icon=":material/trending_up:"),
    st.Page("pages/6_Model_Performance.py", title="Model Performance", icon=":material/analytics:"),
    st.Page("pages/7_About_Project.py", title="About Project", icon=":material/info:"),
]

navigation = st.navigation(pages)
navigation.run()

"""Substation Intelligence Agent - Streamlit app.

Run from the project folder:
    streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Substation Intelligence Agent", page_icon=":material/device_thermostat:",
                   layout="wide")

pages = st.navigation([
    st.Page("app_pages/chat.py", title="Chat", icon=":material/chat:", default=True),
    st.Page("app_pages/explorer.py", title="Substation explorer", icon=":material/monitoring:"),
    st.Page("app_pages/about.py", title="How it works", icon=":material/info:"),
])
pages.run()

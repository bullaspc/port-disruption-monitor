"""Streamlit entry point:  streamlit run app.py"""
import os

import streamlit as st

st.set_page_config(page_title="ME Port Disruption Monitor", page_icon="⚓", layout="wide")
# Streamlit Cloud: expose root-level secrets as env vars (normally automatic; this is a fallback)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:  # no secrets.toml locally
    pass

st.navigation([
    st.Page("views/dashboard.py", title="Dashboard", icon="⚓", default=True),
    st.Page("views/vessels.py", title="Vessel tracking", icon="🚢"),
    st.Page("views/admin.py", title="Admin", icon="⚙️"),
]).run()

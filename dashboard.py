#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit Dashboard for AI API Pentester
- Shows state archive snapshots, recon summaries, test executions, exploits
- Auto-refresh with streamlit-autorefresh
"""

import os, json
from datetime import datetime
import pandas as pd
import streamlit as st
import plotly.express as px
from streamlit_autorefresh import st_autorefresh

STATE_FILE = os.getenv("STATE_FILE", "pentest_state.json")

def load_state(path: str):
    if not os.path.exists(path):
        return {"state_id": 0, "history": [], "executed_agents": [], "executed_test_cases": {}}
    with open(path, "r") as f:
        return json.load(f)

st.set_page_config(page_title="AI API Pentester Dashboard", page_icon="🛡️", layout="wide")
st.title("🛡️ AI API Pentester — Dashboard")

st.sidebar.header("Controls")
state_file = st.sidebar.text_input("State file path", STATE_FILE)
refresh_sec = st.sidebar.slider("Auto-refresh (seconds)", 5, 120, 15, step=5)
enable_refresh = st.sidebar.checkbox("Enable auto-refresh", True)

if enable_refresh:
    st_autorefresh(interval=refresh_sec * 1000, key="auto_refresh")

state = load_state(state_file)
st.caption(f"Reading: `{state_file}` | State ID: {state.get('state_id')}")

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Executed Agents", str(len(state.get("executed_agents", []))))
col2.metric("Executed Test Cases", str(len(state.get("executed_test_cases", {}))))
col3.metric("History Entries", str(len(state.get("history", []))))

st.header("📡 Recon Summary")
recon = state.get("recon", {})
if recon:
    st.json(recon)
else:
    st.info("No recon data yet.")

st.header("🧪 AI Payload Fuzzer Summary")
ai_fuzz = state.get("ai_fuzz", [])
if ai_fuzz:
    st.json(ai_fuzz[-1])
else:
    st.info("No AI fuzz results yet.")

st.header("🧩 Test Case Executions")
tests = state.get("test_results", [])
if tests:
    df = pd.DataFrame([{"id": t["test_case"].get("id"), "url": t["response"].get("url"), "status": t["response"].get("status")} for t in tests])
    st.dataframe(df, use_container_width=True)
else:
    st.info("No test executions yet.")

st.header("💥 Exploit Results")
exploits = state.get("exploits", [])
if exploits:
    st.json(exploits)
else:
    st.info("No exploits yet.")

st.markdown("---")
st.caption(f"Last refresh: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")

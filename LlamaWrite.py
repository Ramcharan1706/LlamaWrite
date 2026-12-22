from __future__ import annotations

import io
import re
import sqlite3
from datetime import datetime
from collections import Counter
from pathlib import Path

import streamlit as st
import ollama
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from xml.sax.saxutils import escape

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "llamawrite_history.db"
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"

st.set_page_config(
    page_title="LlamaWrite AI",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main .block-container {max-width: 1120px; padding-top: 2rem;}
    .hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#172554,#4c1d95); color:white; margin-bottom:1.2rem;}

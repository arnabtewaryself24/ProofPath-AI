
from pathlib import Path

import streamlit as st

from app.ui.repository_intelligence import (
    render_repository_intelligence,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSS_PATH = (
    PROJECT_ROOT
    / "app"
    / "ui"
    / "styles"
    / "main.css"
)


st.set_page_config(
    page_title="Repository Intelligence | ProofPath AI",
    page_icon="🔎",
    layout="wide",
)


# Load Repository Intelligence styling
if CSS_PATH.exists():

    with open(
        CSS_PATH,
        "r",
        encoding="utf-8",
    ) as css_file:

        st.markdown(
            f"<style>{css_file.read()}</style>",
            unsafe_allow_html=True,
        )

else:

    st.warning(
        "Repository Intelligence stylesheet was not found."
    )


# Render the existing working application
render_repository_intelligence()

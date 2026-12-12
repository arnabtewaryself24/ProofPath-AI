
import sys
from pathlib import Path

# =========================================================
# 1. ADD PROJECT ROOT TO PYTHON PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================
# 2. IMPORT DEPENDENCIES
# =========================================================

import streamlit as st

from app.ui.repository_intelligence import (
    render_repository_intelligence,
)


# =========================================================
# 3. APPLICATION CONFIGURATION
# =========================================================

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


# =========================================================
# 4. LOAD APPLICATION STYLING
# =========================================================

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


# =========================================================
# 5. RENDER APPLICATION
# =========================================================

render_repository_intelligence()


import streamlit as st

# --------------------------------------------------
# PROOFPATH AI - CENTRAL APPLICATION ENTRY POINT
# --------------------------------------------------

st.set_page_config(
    page_title="ProofPath AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Register all application pages
pages = [
    st.Page(
        "app/dashboard.py",
        title="Main Dashboard",
        icon="🏠",
        default=True
    ),
    st.Page(
        "app/pages/2_Evidence_Intelligence.py",
        title="Evidence Intelligence",
        icon="📊"
    ),
    st.Page(
        "app/pages/3_Human_Review.py",
        title="Human Review",
        icon="👤"
    ),
    st.Page(
        "app/pages/4_Repository_Intelligence.py",
        title="Repository Intelligence",
        icon="🔍"
    ),
    st.Page(
        "app/pages/5_Evaluation_Overview.py",
        title="Evaluation Overview",
        icon="📈"
    )
]

# Navigation
navigation = st.navigation(pages)

# Run selected page
navigation.run()

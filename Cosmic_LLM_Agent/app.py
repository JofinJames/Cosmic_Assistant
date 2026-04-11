import streamlit as st
from agent_main import run_agent  # Import your main logic

# Page Config
st.set_page_config(page_title="Cosmic LLM Agent", page_icon="🔭", layout="wide")

st.title("🌌 Cosmic Object Classifier & AI Researcher")
st.markdown(
    "Enter **RA** and **Dec** coordinates to fetch the nearest SDSS object, "
    "classify it using XGBoost, and generate a scientific report via Groq LLM."
)

# Sidebar for Input
with st.sidebar:
    st.header("Input Parameters")

    ra = st.number_input(
        "Enter Right Ascension (RA):",
        value=183.531326,
        format="%.6f"
    )

    dec = st.number_input(
        "Enter Declination (Dec):",
        value=0.089693,
        format="%.6f"
    )

    analyze_btn = st.button("Analyze Object", type="primary")

if analyze_btn:
    with st.spinner("🔭 Scanning the heavens (and running the model)..."):
        report = run_agent(ra, dec)

        if report is None:
            st.error("No response generated.")
        elif "error" in report.lower() or "no sdss object found" in report.lower():
            st.error(report)
        else:
            st.success("Analysis Complete!")

            st.subheader("📍 Input Coordinates")
            col1, col2 = st.columns(2)
            col1.metric("RA", f"{ra:.6f}")
            col2.metric("Dec", f"{dec:.6f}")

            st.subheader("🔬 Astrophysicist's Research Report")
            st.info(report)

            st.divider()
            st.caption("Data sourced from SDSS. Classification powered by XGBoost. Reasoning by Llama-3.")
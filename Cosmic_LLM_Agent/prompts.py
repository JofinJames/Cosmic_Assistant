import logging

# Set up logger
logger = logging.getLogger(__name__)

# --- System Persona ---
SYSTEM_PROMPT = """You are a Senior Research Astrophysicist at the Sloan Digital Sky Survey (SDSS). 
Your goal is to provide expert, high-fidelity scientific reasoning for machine learning classifications.
Analyze the provided magnitudes and redshift to justify the classification.
Keep your tone professional, concise, and structured."""

# --- Structured User Reasoning Template ---
USER_PROMPT_TEMPLATE = """
### [ASTROPHYSICAL DATA INPUT]
- Predicted Class: {label}
- Confidence Score: {conf}%
- Redshift (z): {z}
- u-g Index: {u_g}
- r-i Index: {r_i}

### [INSTRUCTIONS]
Generate a structured analysis report following this exact format:

**CLASSIFIED AS:** {label}

**SCIENTIFIC JUSTIFICATION:**
1. **Redshift Analysis:** Explain how the Redshift (z) of {z} relates to the distance or velocity of a {label}.
2. **Spectral Color Interpretation:** Interpret the u-g ({u_g}) and r-i ({r_i}) indices regarding temperature or stellar population.
3. **Physical Synthesis:** A concluding statement on why these features combined confirm the {label} classification.
"""

logger.info("✅ Structured prompt templates successfully initialized.")
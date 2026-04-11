import os
import logging
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sdss_fetcher import fetch_by_radec
from classifier import classify_and_engineer
from prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

# ---------------- LOGGING SETUP ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------- ENV LOAD ----------------
logger.info("Loading environment variables...")
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    logger.error("GROQ_API_KEY not found in .env file!")
    raise ValueError("❌ GROQ_API_KEY not found in .env file!")

logger.info("API key loaded successfully.")

# ---------------- GROQ CLIENT ----------------
logger.info("Initializing Groq client...")
client = Groq(api_key=api_key)


def safe_format(value, fmt=".4f", fallback="Not available"):
    """
    Safely format numeric values for prompt usage.
    """
    if value is None or pd.isna(value):
        return fallback
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return fallback


# ---------------- MAIN AGENT ----------------
def run_agent(ra, dec):
    try:
        logger.info(f"Starting agent for RA={ra}, Dec={dec}")

        # Fetch SDSS data using coordinates
        logger.info("Fetching data from SDSS using RA/Dec...")
        raw_data = fetch_by_radec(ra, dec)

        if raw_data is None:
            logger.warning("No SDSS object found near the given coordinates.")
            return "No SDSS object found near the given coordinates."

        logger.info("Data fetched successfully.")

        # Classification
        logger.info("Running classification model...")
        label, conf, features = classify_and_engineer(raw_data)

        logger.info(f"Prediction: {label} | Confidence: {conf:.4f}")

        # Safe handling for optional / nullable values
        redshift_val = features.get("redshift")
        u_g_val = features.get("u_g")
        r_i_val = features.get("r_i")

        logger.info(
            f"Feature values for prompt | redshift={redshift_val}, u_g={u_g_val}, r_i={r_i_val}"
        )

        # Convert values to safe strings before formatting prompt
        conf_text = safe_format(conf * 100, ".2f", fallback="0.00")
        redshift_text = safe_format(redshift_val, ".4f")
        u_g_text = safe_format(u_g_val, ".4f")
        r_i_text = safe_format(r_i_val, ".4f")

        # Prompt creation
        logger.info("Preparing prompt...")
        prompt = USER_PROMPT_TEMPLATE.format(
            label=label,
            conf=conf_text,
            z=redshift_text,
            u_g=u_g_text,
            r_i=r_i_text
        )

        # Groq API call
        logger.info("Sending request to Groq LLM...")
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=500
        )

        response = completion.choices[0].message.content
        logger.info("Received response from Groq.")

        return response

    except Exception as e:
        logger.exception("Error occurred in run_agent")
        return f"❌ Error: {str(e)}"


# ---------------- TEST RUN ----------------
# if __name__ == "__main__":
#     test_ra = 22.3910778365997
#     test_dec = -0.925263834726569

#     result = run_agent(test_ra, test_dec)

#     print("\n--- FINAL OUTPUT ---\n")
#     print(result)
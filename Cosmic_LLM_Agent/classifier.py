import joblib
import pandas as pd
import numpy as np
import os
import logging

# Set up logging for the classifier
logger = logging.getLogger(__name__)

# --- Configuration ---
MODEL_PATH = os.path.join('models', 'sdss_xgb_model.pkl')
ENCODER_PATH = os.path.join('models', 'label_encoder.pkl')

# --- Model Loading ---
try:
    logger.info("🧠 Loading XGBoost model and LabelEncoder from disk...")
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    logger.info("✅ Models loaded successfully.")
except Exception as e:
    logger.critical(f"❌ Failed to load models: {str(e)}", exc_info=True)
    raise

def classify_and_engineer(df):
    """
    Transforms raw SDSS data into the 14-feature set and performs classification.
    """
    try:
        logger.info("🛠️ Starting feature engineering on raw data...")
        
        # 1. Feature Engineering
        # Create a copy to avoid SettingWithCopy warnings if df is a slice
        df = df.copy()
        
        df['u_g'] = df['u'] - df['g']
        df['g_r'] = df['g'] - df['r']
        df['r_i'] = df['r'] - df['i']
        df['i_z'] = df['i'] - df['z']
        
        # log10(redshift + 0.001) to handle potential zero values
        df['log_redshift'] = np.log10(df['redshift'] + 0.001)
        
        # Z-Score for 'r' band (Ensure these match your training session)
        # Using 19.66 and 1.83 as your training defaults
        df['r_zscore'] = (df['r'] - 19.66) / 1.83 
        
        logger.debug("Successfully created engineered features: [u_g, g_r, r_i, i_z, log_redshift, r_zscore]")

        # 2. Match the "Golden Order" (Exactly as the model was trained)
        expected_order = [
            'alpha', 'delta', 'u', 'g', 'r', 'i', 'z', 'redshift', 
            'u_g', 'g_r', 'log_redshift', 'r_zscore', 'r_i', 'i_z'
        ]
        
        # Verification check
        missing_cols = [col for col in expected_order if col not in df.columns]
        if missing_cols:
            logger.error(f"❌ Missing required features for prediction: {missing_cols}")
            raise KeyError(f"Missing columns: {missing_cols}")

        X = df[expected_order]
        logger.info(f"📊 Feature matrix prepared. Order verified.")

        # 3. Predict and Calculate Confidence
        class_idx = model.predict(X)[0]
        probs = model.predict_proba(X)[0]
        confidence = np.max(probs)
        
        # Inverse transform the numeric label back to 'STAR', 'GALAXY', or 'QSO'
        label = le.inverse_transform([class_idx])[0]
        
        logger.info(f"✨ Prediction Complete: {label} with {confidence*100:.2f}% confidence.")
        
        return label, confidence, X.iloc[0].to_dict()

    except Exception as e:
        logger.error(f"⚠️ Error during classification/engineering: {str(e)}", exc_info=True)
        return None, None, None
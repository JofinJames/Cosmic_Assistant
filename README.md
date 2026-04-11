# Cosmic LLM Agent

A real-time system to classify celestial objects (Star, Galaxy, Quasar) using Machine Learning and generate scientific explanations using an LLM.

---

## Overview

This project combines Machine Learning with real-time data retrieval to analyze celestial objects.  
Users provide sky coordinates (RA & Dec), and the system fetches relevant astronomical data from SDSS, performs classification using a trained model, and generates a structured explanation using an LLM.

---

## Workflow

RA, Dec → Data Fetch (SDSS) → Feature Processing → Model Prediction → AI Explanation

---

## Model

- Dataset: SDSS DR17 (Kaggle)
- Model: XGBoost Classifier
- Accuracy: ~98%
- Uses photometric features (u, g, r, i, z) and derived color indices

---

## Tech Stack

- Python  
- Pandas, NumPy  
- XGBoost  
- Astroquery (SDSS)  
- Groq (Llama 3.3)  
- Streamlit  

---

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
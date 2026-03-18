from retriever_test import HybridRetrieverTest
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone
import numpy as np
import logging
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [MCP TEST TOOL] - %(message)s')

retriever = HybridRetrieverTest()
dataframes = {}
LAB_RANGES = {
    '2160-0': {'name': 'Creatinine', 'min': 0.6, 'max': 1.2, 'units': 'mg/dL'},
    '8480-6': {'name': 'Systolic Blood Pressure', 'min': 90, 'max': 120, 'units': 'mm[Hg]'},
    '8462-4': {'name': 'Diastolic Blood Pressure', 'min': 60, 'max': 80, 'units': 'mm[Hg]'},
    '8310-5': {'name': 'Body Temperature', 'min': 36.1, 'max': 37.2, 'units': 'C'},
}

def initialize_tools_test(dataset_split='test'):
    global dataframes
    logging.info(f"--- Initializing EHR tools [TEST] with '{dataset_split}' data ---")
    DATA_PATH = Path(f"data/{dataset_split}_split/")
    df_names = ["observations", "patients", "conditions", "medications", "procedures"]
    for name in df_names:
        try:
            df = pd.read_csv(DATA_PATH / f"{name}.csv")
            for col in df.columns:
                if 'date' in col.lower() or 'start' in col.lower() or 'stop' in col.lower():
                    df[col] = pd.to_datetime(df[col], errors='coerce', utc=True)
            dataframes[name] = df
            logging.info(f"  - Loaded '{name}.csv'")
        except FileNotFoundError:
            logging.warning(f"'{name}.csv' not found. Creating empty dataframe.")
            dataframes[name] = pd.DataFrame()
    logging.info("EHR dataframes [TEST] loaded successfully.")

class QSOFA_Input(BaseModel):
    respiratory_rate: int = Field(..., gt=0)
    systolic_bp: int = Field(..., gt=0)
    gcs_score: int = Field(15, ge=3, le=15)

def search_evidence(patient_id: str, query: str, top_k: int = 5):
    logging.info(f"[TEST] search_evidence called for patient '{patient_id}'")
    results = retriever.search(query=query, patient_id=patient_id, top_k=top_k)
    logging.info(f"  -> Found {len(results)} [TEST] snippets after re-ranking.")
    return results

def get_observations(patient_id: str, observation_keywords: list):
    logging.info(f"[TEST] get_observations called for patient '{patient_id}'")
    obs_df = dataframes.get("observations", pd.DataFrame())
    if obs_df.empty: return []
    patient_obs = obs_df[obs_df['PATIENT'] == patient_id]
    keyword_regex = '|'.join(observation_keywords)
    results = patient_obs[patient_obs['DESCRIPTION'].str.contains(keyword_regex, case=False, na=False)]
    return results.sort_values(by='DATE', ascending=False).to_dict('records')

def get_conditions(patient_id: str):
    logging.info(f"[TEST] get_conditions called for patient '{patient_id}'")
    cond_df = dataframes.get("conditions", pd.DataFrame())
    if cond_df.empty: return []
    return cond_df[cond_df['PATIENT'] == patient_id].to_dict('records')

def get_medications(patient_id: str):
    logging.info(f"[TEST] get_medications called for patient '{patient_id}'")
    med_df = dataframes.get("medications", pd.DataFrame())
    if med_df.empty: return []
    return med_df[med_df['PATIENT'] == patient_id].to_dict('records')

def lab_interpretation(lab_code: str, value: float):
    logging.info(f"[TEST] lab_interpretation called for code '{lab_code}'")
    if lab_code in LAB_RANGES:
        ref = LAB_RANGES[lab_code]
        if value < ref['min']: return {"name": ref['name'], "value": value, "interpretation": "low", "abnormal": True}
        elif value > ref['max']: return {"name": ref['name'], "value": value, "interpretation": "high", "abnormal": True}
        else: return {"name": ref['name'], "value": value, "interpretation": "normal", "abnormal": False}
    return {"name": "Unknown Lab", "value": value, "interpretation": "unknown_range", "abnormal": None}

def calc_qsofa(inputs: QSOFA_Input):
    logging.info(f"[TEST] calc_qsofa called with inputs: {inputs.dict()}")
    score = 0
    if inputs.respiratory_rate >= 22: score += 1
    if inputs.systolic_bp <= 100: score += 1
    if inputs.gcs_score < 15: score += 1
    return {"qsofa_score": score, "sepsis_alert": score >= 2}

def calc_egfr(creatinine: float, age: int, sex: str, race: str):
    logging.info(f"[TEST] calc_egfr called for patient")
    k, alpha = (0.7, -0.329) if sex.upper() == 'F' else (0.9, -0.411)
    race_factor = 1.212 if race == 'black' else 1.0
    egfr = 141 * min(creatinine / k, 1)**alpha * max(creatinine / k, 1)**-1.209 * 0.993**age * (1.018 if sex.upper() == 'F' else 1) * race_factor
    abnormal = egfr < 60
    return {"egfr": round(egfr, 2), "abnormal": abnormal}


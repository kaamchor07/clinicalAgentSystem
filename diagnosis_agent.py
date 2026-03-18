# diagnosis_agent.py
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from pathlib import Path
import logging

DIAGNOSIS_MODEL_PATH = Path("models/diagnosis-classifier")

# Initialize pipeline as a global variable to avoid reloading
diagnosis_pipeline = None
try:
    if DIAGNOSIS_MODEL_PATH.exists():
        logging.info("Found fine-tuned diagnosis model. Loading it.")
        tokenizer = AutoTokenizer.from_pretrained(DIAGNOSIS_MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(DIAGNOSIS_MODEL_PATH)
        diagnosis_pipeline = pipeline("text-classification", model=model, tokenizer=tokenizer, device=0)
    else:
        logging.info("No fine-tuned diagnosis model found. Will use rule-based logic.")
except Exception as e:
    logging.error(f"Failed to load fine-tuned diagnosis model: {e}. Falling back to rules.")
    diagnosis_pipeline = None

DIAGNOSIS_MAP = {
    "diabetes": {"code": "E11.9", "description": "Type 2 diabetes mellitus"},
    "metformin": {"code": "E11.9", "description": "Type 2 diabetes mellitus"},
    "hypertension": {"code": "I10", "description": "Essential (primary) hypertension"},
    "lisinopril": {"code": "I10", "description": "Essential (primary) hypertension"},
    "sinusitis": {"code": "J32.9", "description": "Chronic sinusitis"},
    "sepsis": {"code": "A41.9", "description": "Sepsis, unspecified organism"},
    "kidney": {"code": "N18.9", "description": "Chronic kidney disease"}
}

def run_diagnosis_agent(qa_evidence_list: list, triage_results: list):
    print("\n" + "="*50)
    print("Diagnosis Agent Activated")
    
    combined_text = " ".join([item['text'] for item in qa_evidence_list]).lower()
    triage_summary = " ".join([f"{res.get('name', '')} is {res.get('interpretation', '')}" for res in triage_results])
    combined_text += " " + triage_summary.lower()

    for item in triage_results:
        if item.get('sepsis_alert'): combined_text += " sepsis"
        if item.get('abnormal') and item.get('test') == 'eGFR': combined_text += " kidney"
    
    if diagnosis_pipeline:
        logging.info("Using fine-tuned model for diagnosis...")
        results = diagnosis_pipeline(combined_text, top_k=3)
        final_predictions = [res['label'] for res in results]
        final_confidences = [round(res['score'], 2) for res in results]
    else:
        logging.info("Using rule-based logic for diagnosis...")
        predictions, confidences = [], []
        for keyword, diagnosis in DIAGNOSIS_MAP.items():
            if keyword in combined_text:
                if diagnosis['code'] not in predictions:
                    predictions.append(diagnosis['code'])
                    confidence = 0.6 + (0.1 * combined_text.count(keyword))
                    confidences.append(min(confidence, 0.95))
        sorted_results = sorted(zip(predictions, confidences), key=lambda x: x[1], reverse=True)
        final_predictions = [r[0] for r in sorted_results]
        final_confidences = [round(r[1], 2) for r in sorted_results]

    logging.info(f"Generated {len(final_predictions)} potential diagnoses.")
    return {"predictions": final_predictions, "confidences": final_confidences}
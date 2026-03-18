# Clinical Agent System

A comprehensive clinical decision support system that integrates retrieval-augmented generation (RAG) with clinical reasoning. This system combines semantic and keyword-based search, evidence retrieval, medical triage, and automated diagnosis prediction to support clinical workflows using electronic health record (EHR) data.

## Overview

The Clinical Agent System builds upon ClinicalBERT, a domain-specific language model for clinical text, to create a multi-stage clinical decision pipeline:

1. **Retrieval**: Hybrid search (BM25 + semantic embeddings via FAISS) over clinical evidence snippets
2. **Evidence Extraction**: Query-answer pairs with citation tracking from EHR data
3. **Clinical Triage**: QSOFA scoring and interpretive lab value analysis
4. **Diagnosis Prediction**: Rule-based and ML-backed diagnosis code generation (ICD-10 compatible)

This system is designed to process patient cohorts and generate structured clinical outputs for research and clinical decision support applications.

## Repository Structure

### Core Components

- **build_retriever.py** - Constructs dual-index retrieval system:
  - BM25 index for keyword-based search
  - FAISS index with ClinicalBERT embeddings for semantic search
  - Loads LoRA-fine-tuned adapter if available

- **diagnosis_agent.py** - Diagnosis prediction engine:
  - Rule-based diagnosis mapping for keywords
  - Optional fine-tuned sequence classifier support
  - Generates predicted ICD-10 codes with confidence scores

- **mcp_tools.py** - Medical decision support functions:
  - EHR data querying (observations, conditions, medications, procedures)
  - Clinical calculators: QSOFA score, eGFR calculation
  - Lab value interpretation with clinical reference ranges
  - Evidence search wrapper with patient context

### Testing & Generation

- **build_retriever_test.py** - Test variant of index building pipeline
- **mcp_tools_test.py** - Test utilities for EHR tools with test dataset split
- **generate_retrieval_results_test.py** - Generates retrieval rankings with scores
- **generate_submission_files_test.py** - Orchestrates full clinical pipeline for test cohort:
  - QA agent results
  - Triage agent output
  - Diagnosis predictions
- **generate_system_metrics_test.py** - Collects hardware/environment metrics (CPU, GPU, RAM, disk)

### Data Structure

```
data/
├── train_split/           # Training dataset
│   ├── patients.csv       # Patient demographics
│   ├── conditions.csv     # Diagnosis history
│   ├── medications.csv    # Active/historical medications
│   ├── observations.csv   # Lab values, vital signs
│   └── procedures.csv     # Medical procedures
└── test_split/            # Test/evaluation dataset
    ├── patients.csv
    ├── conditions.csv
    ├── medications.csv
    ├── observations.csv
    └── procedures.csv
```

### Models and Output

- **models/** - Fine-tuned model weights and adapters:
  - clinicalbert-dapt-lora/ - LoRA adapter for ClinicalBERT domain adaptation
  - diagnosis-classifier/ (optional) - Fine-tuned sequence classifier

- **output/** - Generated artifacts:
  - bm25_index.pkl - BM25 index for keyword search
  - faiss_index.bin - FAISS index with embeddings
  - snippet_list.pkl - Serialized evidence snippets
  - evidence_snippets.json - Input evidence corpus
  - diagnosis_results.jsonl - Predictions output

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- CUDA 11.0+ (optional, for GPU acceleration)

### Setup Steps

1. Clone the repository:
```bash
git clone <repository-url>
cd clinical_agent_system_v4
```

2. Create a Python virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### GPU Support (Optional)

For CUDA-enabled GPU acceleration, install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

For CPU-only installations, the default PyTorch from requirements.txt will work.

## Usage

### Building Retrieval Indices

```bash
python build_retriever.py
```

Prerequisites:
- `output/evidence_snippets.json` must exist with clinical evidence snippets
- Pre-trained ClinicalBERT model will be downloaded automatically
- LoRA adapter at `models/clinicalbert-dapt-lora/` is optional but recommended

Output:
- `output/bm25_index.pkl` - BM25 keyword index
- `output/faiss_index.bin` - FAISS semantic index
- `output/snippet_list.pkl` - Serialized snippet references

### Running the Full Clinical Pipeline

```bash
python generate_submission_files_test.py
```

This script executes the complete workflow:
1. Loads test split EHR dataframes from CSV files
2. For each patient:
   - Generates clinical inquiry
   - Performs hybrid retrieval of evidence
   - Runs triage assessment
   - Predicts diagnoses
3. Generates output JSONL files:
   - `qa_results.jsonl` - Question-answer pairs with citations
   - `triage_results.jsonl` - Triage scores and lab interpretations
   - `diagnosis_results.jsonl` - Predicted ICD-10 codes with confidence

### Collecting System Information

```bash
python generate_system_metrics_test.py
```

Generates `system_metrics.json` containing:
- Platform and Python version
- CPU count (logical and physical)
- RAM availability
- Disk space
- GPU availability and VRAM (if CUDA available)
- Process memory usage
- Timestamp and collection duration

### Direct API Usage Example

```python
from mcp_tools import initialize_tools, search_evidence, get_observations, calc_qsofa, calc_egfr

# Initialize with training data
initialize_tools(dataset_split='train')

# Search for clinical evidence
results = search_evidence(
    patient_id='patient_001',
    query='diabetes mellitus type 2 complications',
    top_k=5
)
print(f"Retrieved {len(results)} evidence snippets")

# Get patient observations
observations = get_observations(
    patient_id='patient_001',
    observation_keywords=['glucose', 'A1C', 'creatinine', 'eGFR']
)
print(f"Found {len(observations)} relevant observations")

# Calculate QSOFA score for sepsis risk
from mcp_tools import QSOFA_Input
qsofa_result = calc_qsofa(QSOFA_Input(
    respiratory_rate=20,
    systolic_bp=110,
    gcs_score=15
))
print(f"QSOFA Score: {qsofa_result['qsofa_score']}")
print(f"Sepsis Alert: {qsofa_result['sepsis_alert']}")

# Calculate eGFR with demographic adjustment
egfr_result = calc_egfr(
    creatinine=1.2,
    age=65,
    sex='M',
    race='white'
)
print(f"eGFR: {egfr_result['egfr']} mL/min/1.73m2")
```

## Models and Fine-tuning

### ClinicalBERT

The system uses `emilyalsentzer/Bio_ClinicalBERT` as the base model for semantic embeddings. ClinicalBERT is pre-trained on 1.2B words from MIMIC-III clinical notes, providing strong domain knowledge for clinical NLP tasks.

To use a custom fine-tuned variant:
1. Place LoRA adapter files in `models/clinicalbert-dapt-lora/`:
   - adapter_config.json
   - adapter_model.safetensors
   - tokenizer files (tokenizer.json, vocab.txt, etc.)
2. Run `build_retriever.py` - it will auto-detect and load the adapters

### Diagnosis Classifier

For ML-based diagnosis prediction instead of rule-based mapping, place a fine-tuned sequence classifier at:
```
models/diagnosis-classifier/
├── pytorch_model.bin
├── config.json
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

When available, `diagnosis_agent.py` will use this classifier instead of keyword-based rules.

## Key Features

- **Hybrid Retrieval System**: Combines keyword search (BM25) with semantic embeddings (FAISS) for robust evidence retrieval
- **Clinical Calculations**: Built-in QSOFA scoring and eGFR calculation with demographic adjustment
- **Lab Value Interpretation**: Reference ranges for common lab test codes (Creatinine, Blood Pressure, Temperature)
- **ICD-10 Support**: Maps diagnoses to standard ICD-10-CM codes for clinical interoperability
- **Train/Test Splits**: Separate datasets for model development and evaluation
- **Scalable Pipeline**: Processes entire patient cohorts end-to-end
- **Structured Output**: JSONL format for streaming and integration with downstream systems

## Dependencies

Core packages (see requirements.txt for complete specifications):

- **pandas** - Data manipulation and CSV handling
- **numpy** - Numerical computing and array operations
- **torch** - Deep learning framework for embeddings
- **transformers** - Hugging Face models (ClinicalBERT)
- **faiss-cpu/faiss-gpu** - Efficient vector similarity search
- **rank-bm25** - BM25 keyword search implementation
- **peft** - Parameter-efficient fine-tuning (LoRA adapters)
- **pydantic** - Data validation and typing
- **psutil** - System metrics collection

## Output Formats

All output files use line-delimited JSON (JSONL) for streaming efficiency.

### qa_results.jsonl
```json
{
  "case_id": "patient_001",
  "question": "What are the patient's major chronic conditions, medications, and recent procedures?",
  "answer": "Patient has diabetes, hypertension treated with lisinopril...",
  "citations": ["snippet_001", "snippet_045", "snippet_089"]
}
```

### triage_results.jsonl
```json
{
  "patient_id": "patient_001",
  "qsofa_score": 1,
  "sepsis_alert": false,
  "lab_interpretations": [
    {"name": "Creatinine", "value": 1.2, "interpretation": "normal", "abnormal": false},
    {"name": "Systolic Blood Pressure", "value": 140, "interpretation": "high", "abnormal": true}
  ]
}
```

### diagnosis_results.jsonl
```json
{
  "patient_id": "patient_001",
  "predictions": ["E11.9", "I10", "J32.9"],
  "confidences": [0.92, 0.85, 0.68]
}
```

## Contributing

1. Follow PEP 8 style guidelines for Python code
2. Add unit tests for new functionality
3. Update documentation and docstrings
4. Create descriptive commit messages
5. Test with both train and test splits before submitting changes

## Troubleshooting

### FAISS Index Build Takes Too Long
- The semantic embedding step is GPU-accelerated when CUDA is available
- Check GPU availability: `torch.cuda.is_available()`
- Reduce batch_size in build_retriever.py if running out of memory

### Missing Data Files
- Ensure `data/train_split/` and `data/test_split/` directories exist
- CSV files should have standard medical data columns (PATIENT, DATE, VALUE, etc.)

### Model Download Fails
- ClinicalBERT is downloaded automatically from Hugging Face
- Check internet connectivity and disk space
- Models cache in ~/.cache/huggingface/

## License

[Add appropriate license]

## Acknowledgments

- ClinicalBERT model: Alsentzer et al. (2019)
- MIMIC-III dataset for clinical training data
- Hugging Face Transformers library
- Facebook Research FAISS library

## Contact

For questions, issues, or contributions, please create a GitHub issue or contact the project maintainers.

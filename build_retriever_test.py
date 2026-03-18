import json
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import torch
from peft import PeftModel
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

SNIPPET_FILE = Path("output_test/evidence_snippets_test.json")
OUTPUT_PATH = Path("output_test/")
BM25_INDEX_FILE = OUTPUT_PATH / "bm25_index_test.pkl"
FAISS_INDEX_FILE = OUTPUT_PATH / "faiss_index_test.bin"
SNIPPET_LIST_FILE = OUTPUT_PATH / "snippet_list_test.pkl"
BASE_MODEL = 'emilyalsentzer/Bio_ClinicalBERT'
LORA_ADAPTER_PATH = Path("models/clinicalbert-dapt-lora")

def build_and_save_indices_test():
    print("--- Starting Test Index Construction ---")
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading test snippets from '{SNIPPET_FILE}'...")
    with open(SNIPPET_FILE, 'r') as f: snippets = json.load(f)
    with open(SNIPPET_LIST_FILE, 'wb') as f: pickle.dump(snippets, f)
    corpus = [s['text'] for s in snippets]
    print(f"Loaded {len(corpus)} test snippets into the corpus.")

    print("\n--- Building BM25 (Keyword) Index [TEST] ---")
    tokenized_corpus = [doc.lower().split(" ") for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_INDEX_FILE, 'wb') as f: pickle.dump(bm25, f)
    print(f"BM25 index [TEST] built and saved to '{BM25_INDEX_FILE}'")

    print("\n--- Building FAISS (Semantic) Index [TEST] ---")
    print(f"Loading base model '{BASE_MODEL}'...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(BASE_MODEL)

    if LORA_ADAPTER_PATH.exists():
        print(f"Found LoRA adapters at '{LORA_ADAPTER_PATH}'. Attaching to model...")
        model = PeftModel.from_pretrained(model, str(LORA_ADAPTER_PATH))
        print("LoRA adapters attached successfully.")
    else:
        print("No local LoRA model found. Using default base model.")

    model.to(device)

    print("Generating embeddings for all test snippets...")
    batch_size = 32
    embeddings = []
    for i in range(0, len(corpus), batch_size):
        batch_texts = corpus[i:i+batch_size]
        inputs = tokenizer(batch_texts, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(batch_embeddings)
        if (i // batch_size) % 100 == 0:
            print(f"  Processed batch {i // batch_size} of {max(1, len(corpus) // batch_size)}")

    if len(embeddings) == 0:
        embeddings = np.zeros((0, 768), dtype=np.float32)
    else:
        embeddings = np.vstack(embeddings)
    embedding_dim = embeddings.shape[1] if embeddings.size else 768
    print(f"Generated {len(embeddings)} embeddings with dimension {embedding_dim}.")

    index = faiss.IndexFlatL2(embedding_dim)
    if embeddings.size:
        index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    print(f"FAISS index [TEST] built with {index.ntotal} vectors and saved to '{FAISS_INDEX_FILE}'")
    print("\n--- Test Index Construction Complete ---")

if __name__ == "__main__":
    build_and_save_indices_test()


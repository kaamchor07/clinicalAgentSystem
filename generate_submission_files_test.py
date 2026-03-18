import json
import pandas as pd
from pathlib import Path

import mcp_tools_test as mcp_tools
from qa_agent_test import ClinicalQAAgentTest
from triage_agent_test import TriageAgentTest
from diagnosis_agent import run_diagnosis_agent

def generate_submission_files_test():
    print("--- STARTING V4 TEST SUBMISSION FILE GENERATION ---")
    mcp_tools.initialize_tools_test(dataset_split='test')
    
    output_path = Path("./")
    # Write to both test-suffixed and final deliverable filenames
    qa_output_file_test = output_path / "qa_results_test.jsonl"
    triage_output_file_test = output_path / "triage_results_test.jsonl"
    diagnosis_output_file_test = output_path / "diagnosis_results_test.jsonl"

    qa_output_file_final = output_path / "qa_results.jsonl"
    triage_output_file_final = output_path / "triage_results.jsonl"
    diagnosis_output_file_final = output_path / "diagnosis_results.jsonl"
    
    for f in [
        qa_output_file_test, triage_output_file_test, diagnosis_output_file_test,
        qa_output_file_final, triage_output_file_final, diagnosis_output_file_final
    ]:
        if f.exists(): f.unlink()

    test_patients_df = mcp_tools.dataframes.get("patients", pd.DataFrame())
    if test_patients_df.empty:
        print("ERROR: Test patients dataframe is empty.")
        return
        
    test_patient_ids = test_patients_df['Id'].tolist()
    print(f"Found {len(test_patient_ids)} patients in the test set. Starting pipeline...")

    qa_agent = ClinicalQAAgentTest()

    for i, patient_id in enumerate(test_patient_ids):
        print(f"\n--- Processing Patient {i+1}/{len(test_patient_ids)}: {patient_id} ---")
        case_id = f"{patient_id}"
        question = "What are the patient's major chronic conditions, medications, and recent procedures?"
        
        qa_evidence_list, citations, qa_answer = qa_agent.run(patient_id=patient_id, question=question)
        triage_agent = TriageAgentTest(patient_id=patient_id)
        triage_results = triage_agent.run()
        diagnosis_output = run_diagnosis_agent(qa_evidence_list=qa_evidence_list, triage_results=triage_results)
        
        qa_json = {"case_id": case_id, "question": question, "answer": qa_answer, "citations": citations}
        for path in [qa_output_file_test, qa_output_file_final]:
            with open(path, 'a') as f:
                f.write(json.dumps(qa_json) + "\n")
            
        for result in triage_results:
            triage_json = {"case_id": case_id, **result}
            for path in [triage_output_file_test, triage_output_file_final]:
                with open(path, 'a') as f:
                    f.write(json.dumps(triage_json) + "\n")

        diag_json = {"case_id": case_id, "predictions": diagnosis_output["predictions"], "confidences": diagnosis_output["confidences"], "evidence_ids": citations}
        for path in [diagnosis_output_file_test, diagnosis_output_file_final]:
            with open(path, 'a') as f:
                f.write(json.dumps(diag_json) + "\n")
            
    print(f"\n--- TEST SUBMISSION FILE GENERATION COMPLETE ---")

if __name__ == "__main__":
    generate_submission_files_test()


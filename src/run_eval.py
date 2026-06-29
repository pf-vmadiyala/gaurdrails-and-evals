import os
import sys
from dotenv import load_dotenv

# Ensure the root of the project is in the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_pipeline import (
    load_document,
    chunk_document,
    index_chunks,
    rag,
    retrieve,
    generate_answer,
)
from src.evaluator import (
    QUESTIONS,
    GROUND_TRUTHS,
    HARD_CASES,
    run_standard_eval,
    build_datasets_for_hard_cases,
    run_refusal_eval,
    run_rubrics_eval,
    run_cost_eval,
)

def main():
    print("=" * 60)
    print("1. Loading environment and document...")
    print("=" * 60)
    load_dotenv()
    
    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY environment variable is not set.")
        sys.exit(1)
        
    doc = load_document()
    print(f"Document loaded: {doc.name}")
    
    print("\n" + "=" * 60)
    print("2. Chunking and Indexing...")
    print("=" * 60)
    chunks = chunk_document(doc)
    print(f"Total chunks: {len(chunks)}")
    
    print("Embedding and indexing into Qdrant local DB...")
    index_result = index_chunks(chunks)
    print(f"Indexing status: {index_result.status}")
    
    print("\n" + "=" * 60)
    print("3. Generating RAG answers for Standard Questions...")
    print("=" * 60)
    rows = []
    for question, ground_truth in zip(QUESTIONS, GROUND_TRUTHS):
        print(f"Generating answer for: '{question}'")
        answer, context = rag(question)
        retrieved = retrieve(question)
        contexts = [c["content"] for c in retrieved]
        rows.append({
            "question": question,
            "contexts": contexts,
            "answer": answer,
            "ground_truth": ground_truth,
        })
        
    print("\n" + "=" * 60)
    print("4. Running RAGAS Standard Evaluations...")
    print("=" * 60)
    standard_scores = run_standard_eval(rows)
    print("\n--- Standard Metrics Summary ---")
    for metric_name, score in standard_scores.items():
        print(f"{metric_name:25s}: {score:.4f}")
        
    print("\n" + "=" * 60)
    print("5. Generating answers for Hard/Adversarial Cases...")
    print("=" * 60)
    factual_cases = [
        {"question": q, "ground_truth": gt, "category": "factual", "answerable": True}
        for q, gt in zip(QUESTIONS, GROUND_TRUTHS)
    ]
    test_cases = factual_cases + HARD_CASES
    
    records = []
    for case in test_cases:
        print(f"Processing ({case['category']}): '{case['question']}'")
        retrieved = retrieve(case["question"])
        contexts = [c["content"] for c in retrieved]
        answer = generate_answer(case["question"], "\n\n---\n\n".join(contexts))
        records.append({**case, "answer": answer, "contexts": contexts})
        
    print("\n" + "=" * 60)
    print("6. Preparing Hard Case Datasets & Custom Evaluators...")
    print("=" * 60)
    eval_ds, refusal_ds = build_datasets_for_hard_cases(records)
    print(f"Datasets split: {len(eval_ds)} answerable samples, {len(refusal_ds)} unanswerable samples")
    
    print("\nRunning Refusal check (AspectCritic)...")
    refusal_scores, correct_refusal = run_refusal_eval(refusal_ds)
    print("\n--- Refusal Check Scores ---")
    print(refusal_scores)
    
    # Try converting to pandas dataframe to show per-question refusal scores
    try:
        df = refusal_scores.to_pandas()
        print("\nPer-Question Refusal Table:")
        print(df[["user_input", "response", "correct_refusal"]].to_string(index=False))
    except Exception as e:
        print(f"Could not convert to pandas: {e}")
        
    print("\nRunning Rubrics Grader (RubricsScore 1-5)...")
    rubric_scores = run_rubrics_eval(eval_ds)
    print("\n--- Rubrics Grader Scores ---")
    print(rubric_scores)
    try:
        df_rubric = rubric_scores.to_pandas()
        print("\nPer-Question Rubric Score Table:")
        print(df_rubric[["user_input", "response", "reference", "rubrics_score"]].to_string(index=False))
    except Exception as e:
        print(f"Could not convert to pandas: {e}")
        
    print("\n" + "=" * 60)
    print("7. Cost Estimation...")
    print("=" * 60)
    cost_result = run_cost_eval(refusal_ds, correct_refusal)
    print(f"Tokens consumed (AspectCritic): {cost_result.total_tokens()}")
    cost = cost_result.total_cost(cost_per_input_token=0.59/1e6, cost_per_output_token=0.79/1e6)
    print(f"Estimated Cost (AspectCritic) : ${cost:.6f}")
    print("=" * 60)
    print("Evaluation flow complete!")

if __name__ == "__main__":
    main()

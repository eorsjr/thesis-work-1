import os
import transformers
import torch
import pandas as pd
from itertools import permutations
from dotenv import load_dotenv
from huggingface_hub import login

def load_llama_pipeline(model_id):
    pipeline = transformers.pipeline(
        "text-generation",
        model=model_id,
        model_kwargs={"dtype": torch.bfloat16},
        device_map="auto",
    )
    return pipeline

def get_triplet(row, alt_ids):
    alt_keys = [f"alt{i}" for i in alt_ids]
    return {
        "ground_truth": row["ground_truth"],
        "altA": row[alt_keys[0]],
        "altB": row[alt_keys[1]],
        "altC": row[alt_keys[2]],
        "alt_order": alt_keys
    }

def make_triplet_ranking_prompt(gt, a, b, c):
    return f"""Ground truth: "{gt}"

Below are three alternative translations of the same sentence. Please rank them from most similar to least similar in meaning compared to the ground truth.

A: "{a}"
B: "{b}"
C: "{c}"

Your response must follow these rules:

1. Rank all three options exactly once.
2. Each option (A, B, C) must appear one time only.
3. Use the strict format: 'A > B > C'
   - Three letters (A, B, C)
   - Two '>' symbols
4. Do not include any other text, explanation, or punctuation.
5. The response must contain only the ranking.

For example (the order is just an example): 'A > C > B'
"""

def query_llama_triplet(prompt, pipeline, temperature, max_tokens):
    messages=[
            {"role": "system", "content": "You are a linguistic evaluator. Your task is to rank alternative translations by their similarity to a ground truth sentence."},
            {"role": "user", "content": prompt}
        ]
    response = pipeline(
        messages,
        max_new_tokens=max_tokens,
        temperature=temperature,
        pad_token_id=128001
    )
    return response[0]["generated_text"][-1]["content"].strip()

def generate_results(df, num_attempts, num_sentences, pipeline, temperature=0.3, max_tokens=100):
    triplet_permutations = list(permutations([1, 2, 3]))
    results = []
    my_index=0

    for i in range(num_attempts):
        for row_idx in range(num_sentences):
            row = df.iloc[row_idx]
            for perm_id, alt_ids in enumerate(triplet_permutations):
                triplet = get_triplet(row, alt_ids)
                prompt = make_triplet_ranking_prompt(
                    triplet["ground_truth"],
                    triplet["altA"],
                    triplet["altB"],
                    triplet["altC"]
                )
                output = query_llama_triplet(prompt, pipeline, temperature, max_tokens)
                
                print(my_index, output)
                my_index = my_index + 1
                
                results.append({
                    "run_id": i,
                    "row_index": row_idx,
                    "perm_id": perm_id,
                    "alt_order": triplet["alt_order"],
                    "response": output
                })
    output_path = "./data/output/ranking/llama/triplet_ranking_results.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)
    
def main():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
        
    if token:
        print("HF_TOKEN found successfully.")
        login(token=token)
    else:
        print("Error: Hugging Face token not found. Please set HF_TOKEN environment variable.")
        
    model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    
    pipeline=load_llama_pipeline(model_id)

        
    df = pd.read_csv("./data/input/translation_versions.csv", header=None)
    df = df.iloc[:, :12]
    df.columns = ["gloss", "ground_truth"] + [f"alt{i}" for i in range(1, 11)]
    
    num_attempts = 10
    num_sentences = 100
    generate_results(df, num_attempts, num_sentences, pipeline)
                
if __name__ == "__main__":
    main()
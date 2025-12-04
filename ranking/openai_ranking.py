import os
import pandas as pd
from openai import OpenAI
from itertools import permutations
from dotenv import load_dotenv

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

Your response should give a ranking in this format: A > B > C (or any other order). Please do not include any other text in your response.
"""

def query_openai_triplet(prompt, client, model, temperature, max_tokens):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a linguistic evaluator. Your task is to rank alternative translations by their similarity to a ground truth sentence."},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()

def generate_results(df, num_attempts, num_sentences, client, model="gpt-4o-mini", temperature=0.3, max_tokens=100):
    triplet_permutations = list(permutations([1, 2, 3]))
    results = []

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
                output = query_openai_triplet(prompt, client, model, temperature, max_tokens)
                print(output)
                results.append({
                    "run_id": i,
                    "row_index": row_idx,
                    "perm_id": perm_id,
                    "alt_order": triplet["alt_order"],
                    "response": output
                })
    output_path = "./data/output/triplet_ranking_results_openai.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)
       
def main():
    load_dotenv()
    api_key = os.getenv("API_KEY")
    if api_key:
        print("API_KEY found successfully.")
    else:
        print("Error: API_KEY not found. Please set API_KEY environment variable.")
    client = OpenAI(api_key=api_key)
    
    df = pd.read_csv("./data/input/translation_versions.csv", header=None)
    df = df.iloc[:, :12]
    df.columns = ["gloss", "ground_truth"] + [f"alt{i}" for i in range(1, 11)]
    
    num_attempts = 10
    num_sentences = 100
    generate_results(df, num_attempts, num_sentences, client)
                
if __name__ == "__main__":
    main()
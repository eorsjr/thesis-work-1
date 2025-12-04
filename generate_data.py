from datasets import load_dataset
from tqdm import tqdm
import os

# Load dataset
ds = load_dataset("agentlans/high-quality-english-sentences")
sentences = ds['train']['text'][:1000]

# File path
file_path = "data/input/1000_sentences.txt"

# Create directories if they do not exist
os.makedirs(os.path.dirname(file_path), exist_ok=True)

# Write sentences to file
with open(file_path, "w") as file:
    for i,sentence in enumerate(tqdm(sentences, desc="Writing sentences"), start=1):
        file.write(f"{sentence}\n")

print(f"File saved: {file_path}")
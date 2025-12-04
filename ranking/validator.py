import pandas as pd
import re

df = pd.read_csv("./data/output/ranking/llama/triplet_ranking_results_3.csv")

pattern = re.compile(r"^[ABC]\s*>\s*[ABC]\s*>\s*[ABC]\s*$")

def is_valid_ranking(text):
    if not isinstance(text, str):
        return False
    if not pattern.match(text.strip()):
        return False

    letters = [c for c in text if c in "ABC"]
    return len(letters) == 3 and len(set(letters)) == 3

invalid_rows = df[~df["response"].apply(is_valid_ranking)]

print("Number of invalid rows:", len(invalid_rows), '\n')
print(invalid_rows)
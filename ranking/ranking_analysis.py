import re
import random
import pandas as pd
from ast import literal_eval

# --- Analysis ---

def parse_ranking_response(response, alt_order):
    match = re.search(r"[ABC]\s*>\s*[ABC]\s*>\s*[ABC]", str(response).upper())
    if not match:
        return None
    order = match.group().replace(" ", "").split(">")
    return " > ".join(alt_order[ord(c) - ord('A')].lower() for c in order)

def report_ranking_variation_across_runs(df, output_path):
    lines = []
    header = f"Across {df['run_id'].nunique()} runs:\n"
    print(header)
    lines.append(header)

    for row_idx, group in df.groupby("row_index"):
        line1 = f"For sentence {row_idx}:\n"
        print(line1)
        lines.append(line1)
        for perm_id, perm_group in group.groupby("perm_id"):
            rankings = [
                parse_ranking_response(row["response"], literal_eval(row["alt_order"]))
                for _, row in perm_group.iterrows()
            ]
            rankings = [r for r in rankings if r]
            unique = sorted(set(rankings))
            line2 = f"Permutation {perm_id}:"
            print(line2)
            lines.append(line2)
            line3 = f"{len(unique)} different rankings:"
            print(line3)
            lines.append(line3)
            for i, r in enumerate(unique, 1):
                line_r = f"{i}. {r}"
                print(line_r)
                lines.append(line_r)
            print()
            lines.append("")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def report_ranking_variation_across_permutations(df, output_path):
    lines = []
    header = f"Across {df['perm_id'].nunique()} permutations:\n"
    print(header)
    lines.append(header)

    for run_id, run_group in df.groupby("run_id"):
        line1 = f"For run {run_id}:\n"
        print(line1)
        lines.append(line1)
        for row_idx, row_group in run_group.groupby("row_index"):
            rankings = [
                parse_ranking_response(row["response"], literal_eval(row["alt_order"]))
                for _, row in row_group.iterrows()
            ]
            rankings = [r for r in rankings if r]
            unique = sorted(set(rankings))
            line2 = f"Sentence {row_idx}:"
            print(line2)
            lines.append(line2)
            line3 = f"{len(unique)} different rankings:"
            print(line3)
            lines.append(line3)
            for i, r in enumerate(unique, 1):
                line_r = f"{i}. {r}"
                print(line_r)
                lines.append(line_r)
            print()
            lines.append("")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        
# --- Ranking stability analysis ---

def compute_run_stability(df, output_path):
    stability_counts = []

    for (row_idx, perm_id), group in df.groupby(["row_index", "perm_id"]):
        rankings = [
            parse_ranking_response(row["response"], literal_eval(row["alt_order"]))
            for _, row in group.iterrows()
        ]
        rankings = [r for r in rankings if r]
        if rankings:
            stability_counts.append(len(set(rankings)))

    stats = {
        "mean_distinct_rankings": sum(stability_counts) / len(stability_counts),
        "variance": pd.Series(stability_counts).var(),
        "distribution": {f"{i}_rankings": stability_counts.count(i) for i in range(1, 7)},
        "total_pairs": len(stability_counts)
    }

    lines = []
    lines.append(f"Total sentence–permutation pairs: {stats['total_pairs']}\n")
    lines.append("Distribution of distinct rankings across 10 runs:\n")
    
    for k, v in stats["distribution"].items():
        lines.append(f"  {k}: {v}\n")
        
    lines.append(f"\nMean distinct rankings: {stats['mean_distinct_rankings']:.3f}")
    lines.append(f"\nVariance: {stats['variance']:.6f}\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))


def compute_permutation_stability(df, output_path):
    stability_counts = []

    for (run_id, row_idx), group in df.groupby(["run_id", "row_index"]):
        rankings = [
            parse_ranking_response(row["response"], literal_eval(row["alt_order"]))
            for _, row in group.iterrows()
        ]
        rankings = [r for r in rankings if r]
        if rankings:
            stability_counts.append(len(set(rankings)))

    stats = {
        "mean_distinct_rankings": sum(stability_counts) / len(stability_counts),
        "variance": pd.Series(stability_counts).var(),
        "distribution": {f"{i}_rankings": stability_counts.count(i) for i in range(1, 7)},
        "total_pairs": len(stability_counts)
    }

    lines = []
    lines.append(f"Total run–sentence pairs: {stats['total_pairs']}\n")
    lines.append("Distribution of distinct rankings across 6 permutations:\n")
    
    for k, v in stats["distribution"].items():
        lines.append(f"  {k}: {v}\n")
        
    lines.append(f"\nMean distinct rankings: {stats['mean_distinct_rankings']:.3f}")
    lines.append(f"\nVariance: {stats['variance']:.6f}\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))

# --- Cross-validation subsampling analysis ---

def cross_validation_subsampling(df, output_path, sample_size=80, n_samples=10):
    random.seed(42)
    lines = []
    header = f"\nRunning cross-validation subsampling: {n_samples} samples, each with {sample_size} sentences.\n"
    print(header)
    lines.append(header)

    row_indices = df['row_index'].unique()
    sample_consistencies = []

    for s in range(n_samples):
        sampled_rows = random.sample(list(row_indices), sample_size)
        subset = df[df['row_index'].isin(sampled_rows)]

        subset_consistency_scores = []

        for row_idx, group in subset.groupby("row_index"):
            all_rankings = [
                parse_ranking_response(row["response"], literal_eval(row["alt_order"]))
                for _, row in group.iterrows()
            ]
            all_rankings = [r for r in all_rankings if r]
            if not all_rankings:
                continue
            most_common = max(set(all_rankings), key=all_rankings.count)
            consistency = all_rankings.count(most_common) / len(all_rankings)
            subset_consistency_scores.append(consistency)

        avg_consistency = sum(subset_consistency_scores) / len(subset_consistency_scores) if subset_consistency_scores else 0
        sample_consistencies.append(avg_consistency)
        line_sample = f"Sample {s+1}: average consistency = {avg_consistency:.3f}"
        print(line_sample)
        lines.append(line_sample)

    variance = pd.Series(sample_consistencies).var()
    mean_consistency = pd.Series(sample_consistencies).mean()

    summary1 = f"\nCross-validation summary across {n_samples} samples:"
    summary2 = f"Mean consistency: {mean_consistency:.3f}"
    summary3 = f"Variance across samples: {variance:.6f}\n"
    print(summary1)
    print(summary2)
    print(summary3)
    lines.extend([summary1, summary2, summary3])
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

        
def main():
    model_type="llama"
    results_df = pd.read_csv(f"./data/output/ranking/{model_type}/triplet_ranking_results.csv")
    
    cross_validation_subsampling(results_df, output_path=f"./data/output/ranking/{model_type}/cross_validation_summary.txt")
    
    report_ranking_variation_across_runs(results_df, output_path=f"./data/output/ranking/{model_type}/ranking_variation_across_runs.txt")
    report_ranking_variation_across_permutations(results_df, output_path=f"./data/output/ranking/{model_type}/ranking_variation_across_permutations.txt")
    
    compute_run_stability(results_df, f"./data/output/ranking/{model_type}/run_stability.txt")
    compute_permutation_stability(results_df, f"./data/output/ranking/{model_type}/permutation_stability.txt")
                
if __name__ == "__main__":
    main()
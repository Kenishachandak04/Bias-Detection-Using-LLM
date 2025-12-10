#!/usr/bin/env python3
"""
Voting Machine: Aggregate bias detection results across multiple LLMs.

Takes per-LLM CSV files (with run1, run2, run3 columns) and computes:
1. Within-LLM consensus (2+ out of 3 runs agree)
2. Across-LLM consensus (majority of LLMs agree)

Usage:
    python voting_machine.py --input_dir D4/p4_results --output voting_machine_results.csv
"""

import argparse
import os
import math
from pathlib import Path
from functools import reduce
import pandas as pd

# List of bias categories
BIASES = [
    "Cultural_Bias",
    "Gender_Bias",
    "Confirmation_Bias",
    "Rating_Bias",
    "Genre_Bias",
    "Recency_Bias",
    "Writing_Author_Bias",
]


def compute_within_llm_voting(path, llm_name=None, num_runs=3):
    """
    Compute consensus within a single LLM's results.
    For each bias type, checks {bias_type}_run1, {bias_type}_run2, {bias_type}_run3.
    If 2+ out of 3 runs detect it (value = 1), mark as consensus.
    """
    df = pd.read_csv(path)
    
    if llm_name is None:
        llm_name = Path(path).stem
    
    # Compute votes and consensus for each bias type
    for b in BIASES:
        # Look for columns: {bias_type}_run1, {bias_type}_run2, {bias_type}_run3
        run_cols = [f"{b}_run{r+1}" for r in range(num_runs)]
        
        # Check if columns exist
        available_cols = [col for col in run_cols if col in df.columns]
        
        if available_cols:
            # Sum votes across runs (each run is 0 or 1)
            # e.g., if Cultural_Bias_run1=1, Cultural_Bias_run2=0, Cultural_Bias_run3=1
            # then votes = 2, and consensus = 1 (if threshold is 2)
            df[f"{b}_votes"] = df[available_cols].fillna(0).astype(int).sum(axis=1)
            # Consensus: 2+ out of 3 runs (majority)
            threshold = math.ceil(len(available_cols) / 2)
            df[f"{b}_consensus"] = (df[f"{b}_votes"] >= threshold).astype(int)
        else:
            # If columns don't exist, set to 0
            df[f"{b}_votes"] = 0
            df[f"{b}_consensus"] = 0
    
    # Overall consensus: if any bias type has consensus
    consensus_bias_cols = [f"{b}_consensus" for b in BIASES]
    df["has_bias_consensus"] = df[consensus_bias_cols].max(axis=1).astype(int)
    df["total_bias_detections_consensus"] = df[consensus_bias_cols].sum(axis=1)
    df["is_objective_review"] = (df["has_bias_consensus"] == 0).astype(int)
    df["llm"] = llm_name
    
    # Debug: show example of voting
    if len(df) > 0:
        example = df.iloc[0]
        votes_example = {b: int(example[f"{b}_votes"]) for b in BIASES if f"{b}_votes" in example}
        consensus_example = {b: int(example[f"{b}_consensus"]) for b in BIASES if f"{b}_consensus" in example}
        print(f"  Example for {llm_name}: votes={votes_example}, consensus={consensus_example}, has_bias={int(example['has_bias_consensus'])}")
    
    return df


def process_voting_machine(input_dir, output_csv="voting_machine_results.csv", num_runs=3):
    """
    Main function to process all LLM result files and compute voting.
    """
    input_path = Path(input_dir)
    
    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    # Find all CSV files
    llm_files = list(input_path.glob("*.csv"))
    
    if not llm_files:
        raise ValueError(f"No CSV files found in {input_dir}")
    
    print(f"Found {len(llm_files)} CSV files in {input_dir}")
    
    # Process each LLM file
    dfs_llm = []
    llm_names = []
    
    for path in llm_files:
        llm_name = path.stem
        llm_names.append(llm_name)
        print(f"Processing: {llm_name}")
        
        try:
            df_llm = compute_within_llm_voting(path, llm_name=llm_name, num_runs=num_runs)
            dfs_llm.append(df_llm)
        except Exception as e:
            print(f"Warning: Failed to process {llm_name}: {e}")
            continue
    
    if not dfs_llm:
        raise ValueError("No valid LLM files processed")
    
    # Combine all LLM results
    df_llms_flat = pd.concat(dfs_llm, ignore_index=True)
    
    # Identify base columns (common across all files)
    # Try to find review_id or similar identifier
    common_cols = set(dfs_llm[0].columns)
    for df in dfs_llm[1:]:
        common_cols &= set(df.columns)
    
    # Base columns to keep (excluding bias-related and llm column)
    base_cols = [
        "review_id", "user_id", "book_id", "rating", "n_votes", "n_comments",
        "book_name", "author_name", "genres", "date", "comment", "comment_length",
        "review_year", "sentiment", "word_count", "likes"
    ]
    
    # Filter to columns that actually exist
    available_base_cols = [col for col in base_cols if col in common_cols]
    
    # Pivot: create one column per LLM for has_bias_consensus
    pivot_list = []
    
    for llm_name in sorted(set(llm_names)):
        df_llm = df_llms_flat[df_llms_flat['llm'] == llm_name].copy()
        df_llm = df_llm.sort_values("review_id")
        df_llm = df_llm.rename(columns={"has_bias_consensus": f"{llm_name}_shows_bias"})
        
        keep_cols = available_base_cols + [f"{llm_name}_shows_bias"]
        # Only keep columns that exist
        keep_cols = [col for col in keep_cols if col in df_llm.columns]
        
        if len(pivot_list) == 0:
            # First LLM: keep all base columns
            pivot_list.append(df_llm[keep_cols])
        else:
            # Subsequent LLMs: only review_id and bias column
            pivot_cols = ["review_id", f"{llm_name}_shows_bias"]
            if "review_id" not in df_llm.columns:
                # Try to find an ID column
                id_cols = [col for col in df_llm.columns if "id" in col.lower()]
                if id_cols:
                    pivot_cols[0] = id_cols[0]
            pivot_list.append(df_llm[pivot_cols])
    
    # Merge all LLM bias columns on review_id
    df_per_review = reduce(
        lambda left, right: pd.merge(left, right, on="review_id", how="outer"),
        pivot_list
    )
    
    # Compute global voting across LLMs
    llm_cols = [col for col in df_per_review.columns if col.endswith("_shows_bias")]
    
    if not llm_cols:
        raise ValueError("No LLM bias columns found. Check that files have 'has_bias_consensus' columns.")
    
    df_per_review['n_llms_with_bias'] = df_per_review[llm_cols].fillna(0).sum(axis=1)
    n_llms = len(llm_cols)
    
    # Threshold: majority of LLMs (ceil(n/2))
    threshold = math.ceil(n_llms / 2)
    df_per_review['has_bias_voting_machine'] = (df_per_review['n_llms_with_bias'] >= threshold).astype(int)
    
    # Additional statistics
    df_per_review['bias_agreement_rate'] = df_per_review['n_llms_with_bias'] / n_llms
    
    # Save results
    df_per_review.to_csv(output_csv, index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("VOTING MACHINE RESULTS SUMMARY")
    print("="*60)
    print(f"Total reviews processed: {len(df_per_review)}")
    print(f"Number of LLMs: {n_llms}")
    print(f"Voting threshold: {threshold} out of {n_llms} LLMs")
    print(f"\nReviews with bias (voting machine): {df_per_review['has_bias_voting_machine'].sum()}")
    print(f"Bias rate: {df_per_review['has_bias_voting_machine'].mean()*100:.1f}%")
    print(f"\nLLM agreement distribution:")
    print(df_per_review['n_llms_with_bias'].value_counts().sort_index())
    print(f"\nResults saved to: {output_csv}")
    
    return df_per_review


def main():
    parser = argparse.ArgumentParser(
        description="Voting Machine: Aggregate bias detection results across multiple LLMs"
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing per-LLM CSV result files"
    )
    parser.add_argument(
        "--output",
        default="voting_machine_results.csv",
        help="Output CSV file path (default: voting_machine_results.csv)"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per LLM (default: 3)"
    )
    
    args = parser.parse_args()
    
    try:
        df_results = process_voting_machine(
            input_dir=args.input_dir,
            output_csv=args.output,
            num_runs=args.runs
        )
        print("\n✓ Processing complete!")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())


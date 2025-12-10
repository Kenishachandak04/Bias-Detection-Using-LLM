#!/usr/bin/env python3
"""
Comprehensive Visualization Analysis for Voting Machine Results

This script provides various graph analyses for bias detection voting results.
Run individual sections or all at once.

Usage:
    python visualization_analysis.py --input voting_d4_p4.csv --output_dir plots/
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import argparse

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_data(csv_path):
    """Load voting machine results."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} reviews")
    return df


def plot_1_bias_distribution(df, output_dir):
    """1. Overall bias distribution - How many reviews have bias?"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Pie chart
    bias_counts = df['has_bias_voting_machine'].value_counts()
    axes[0].pie(bias_counts.values, labels=['No Bias', 'Has Bias'], autopct='%1.1f%%', 
                colors=['#2ecc71', '#e74c3c'], startangle=90)
    axes[0].set_title('Overall Bias Distribution', fontsize=14, fontweight='bold')
    
    # Bar chart
    axes[1].bar(['No Bias', 'Has Bias'], bias_counts.values, color=['#2ecc71', '#e74c3c'])
    axes[1].set_ylabel('Number of Reviews', fontsize=12)
    axes[1].set_title('Bias Detection Count', fontsize=14, fontweight='bold')
    for i, v in enumerate(bias_counts.values):
        axes[1].text(i, v + 1, str(v), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/1_bias_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 1_bias_distribution.png")


def plot_2_llm_agreement(df, output_dir):
    """2. LLM Agreement Analysis - How many LLMs agree on bias?"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Distribution of LLM agreement
    agreement_dist = df['n_llms_with_bias'].value_counts().sort_index()
    axes[0].bar(agreement_dist.index, agreement_dist.values, color='steelblue')
    axes[0].set_xlabel('Number of LLMs Detecting Bias', fontsize=12)
    axes[0].set_ylabel('Number of Reviews', fontsize=12)
    axes[0].set_title('LLM Agreement Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xticks(range(6))
    for i, v in enumerate(agreement_dist.values):
        axes[0].text(agreement_dist.index[i], v + 0.5, str(v), ha='center')
    
    # Agreement rate distribution
    axes[1].hist(df['bias_agreement_rate'], bins=20, color='coral', edgecolor='black')
    axes[1].set_xlabel('Bias Agreement Rate', fontsize=12)
    axes[1].set_ylabel('Number of Reviews', fontsize=12)
    axes[1].set_title('Agreement Rate Distribution', fontsize=14, fontweight='bold')
    axes[1].axvline(df['bias_agreement_rate'].mean(), color='red', linestyle='--', 
                    label=f'Mean: {df["bias_agreement_rate"].mean():.2f}')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/2_llm_agreement.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 2_llm_agreement.png")


def plot_3_llm_comparison(df, output_dir):
    """3. Individual LLM Performance Comparison"""
    llm_cols = [col for col in df.columns if col.endswith('_shows_bias')]
    llm_names = [col.replace('_results_shows_bias', '') for col in llm_cols]
    
    # Count bias detections per LLM
    llm_bias_counts = {name: df[col].sum() for name, col in zip(llm_names, llm_cols)}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bar chart
    sorted_llms = sorted(llm_bias_counts.items(), key=lambda x: x[1], reverse=True)
    names, counts = zip(*sorted_llms)
    axes[0].barh(names, counts, color='teal')
    axes[0].set_xlabel('Number of Reviews with Bias Detected', fontsize=12)
    axes[0].set_title('Bias Detection by LLM', fontsize=14, fontweight='bold')
    for i, v in enumerate(counts):
        axes[0].text(v + 0.5, i, str(v), va='center', fontweight='bold')
    
    # Percentage
    total = len(df)
    percentages = [c/total*100 for c in counts]
    axes[1].barh(names, percentages, color='orange')
    axes[1].set_xlabel('Percentage of Reviews (%)', fontsize=12)
    axes[1].set_title('Bias Detection Rate by LLM', fontsize=14, fontweight='bold')
    for i, v in enumerate(percentages):
        axes[1].text(v + 1, i, f'{v:.1f}%', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/3_llm_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 3_llm_comparison.png")


def plot_4_llm_consensus_matrix(df, output_dir):
    """4. LLM Consensus Matrix - Which LLMs agree with each other?"""
    llm_cols = [col for col in df.columns if col.endswith('_shows_bias')]
    llm_names = [col.replace('_results_shows_bias', '') for col in llm_cols]
    
    # Compute correlation/agreement matrix
    consensus_matrix = np.zeros((len(llm_names), len(llm_names)))
    for i, col1 in enumerate(llm_cols):
        for j, col2 in enumerate(llm_cols):
            if i == j:
                consensus_matrix[i, j] = 1.0
            else:
                # Agreement = both 0 or both 1
                agreement = ((df[col1] == df[col2]).sum()) / len(df)
                consensus_matrix[i, j] = agreement
    
    # Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(consensus_matrix, annot=True, fmt='.2f', cmap='RdYlGn', 
                xticklabels=llm_names, yticklabels=llm_names,
                cbar_kws={'label': 'Agreement Rate'}, vmin=0, vmax=1)
    ax.set_title('LLM Consensus Matrix\n(Agreement Rate Between LLMs)', 
                 fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/4_llm_consensus_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 4_llm_consensus_matrix.png")


def plot_5_bias_vs_rating(df, output_dir):
    """5. Bias Detection vs Rating"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Box plot
    biased = df[df['has_bias_voting_machine'] == 1]['rating']
    not_biased = df[df['has_bias_voting_machine'] == 0]['rating']
    
    axes[0].boxplot([not_biased, biased], labels=['No Bias', 'Has Bias'])
    axes[0].set_ylabel('Rating', fontsize=12)
    axes[0].set_title('Rating Distribution by Bias Status', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Stacked bar chart
    rating_bias = pd.crosstab(df['rating'], df['has_bias_voting_machine'])
    rating_bias.plot(kind='bar', stacked=True, ax=axes[1], 
                     color=['#2ecc71', '#e74c3c'], width=0.8)
    axes[1].set_xlabel('Rating', fontsize=12)
    axes[1].set_ylabel('Number of Reviews', fontsize=12)
    axes[1].set_title('Bias Detection by Rating', fontsize=14, fontweight='bold')
    axes[1].legend(['No Bias', 'Has Bias'], loc='upper right')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/5_bias_vs_rating.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 5_bias_vs_rating.png")


def plot_6_bias_vs_sentiment(df, output_dir):
    """6. Bias Detection vs Sentiment"""
    if 'sentiment' not in df.columns:
        print("⚠ Skipping: sentiment column not found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Count plot
    sentiment_bias = pd.crosstab(df['sentiment'], df['has_bias_voting_machine'])
    sentiment_bias.plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'], width=0.8)
    axes[0].set_xlabel('Sentiment', fontsize=12)
    axes[0].set_ylabel('Number of Reviews', fontsize=12)
    axes[0].set_title('Bias Detection by Sentiment', fontsize=14, fontweight='bold')
    axes[0].legend(['No Bias', 'Has Bias'], loc='upper right')
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    
    # Percentage
    sentiment_pct = sentiment_bias.div(sentiment_bias.sum(axis=1), axis=0) * 100
    sentiment_pct.plot(kind='bar', stacked=True, ax=axes[1], 
                       color=['#2ecc71', '#e74c3c'], width=0.8)
    axes[1].set_xlabel('Sentiment', fontsize=12)
    axes[1].set_ylabel('Percentage (%)', fontsize=12)
    axes[1].set_title('Bias Detection Rate by Sentiment', fontsize=14, fontweight='bold')
    axes[1].legend(['No Bias', 'Has Bias'], loc='upper right')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/6_bias_vs_sentiment.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 6_bias_vs_sentiment.png")


def plot_7_bias_vs_word_count(df, output_dir):
    """7. Bias Detection vs Review Length (Word Count)"""
    if 'word_count' not in df.columns:
        print("⚠ Skipping: word_count column not found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram comparison
    biased_words = df[df['has_bias_voting_machine'] == 1]['word_count']
    not_biased_words = df[df['has_bias_voting_machine'] == 0]['word_count']
    
    axes[0].hist([not_biased_words, biased_words], bins=20, 
                 label=['No Bias', 'Has Bias'], color=['#2ecc71', '#e74c3c'], 
                 alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Word Count', fontsize=12)
    axes[0].set_ylabel('Number of Reviews', fontsize=12)
    axes[0].set_title('Review Length Distribution by Bias Status', fontsize=14, fontweight='bold')
    axes[0].legend()
    
    # Box plot
    axes[1].boxplot([not_biased_words, biased_words], labels=['No Bias', 'Has Bias'])
    axes[1].set_ylabel('Word Count', fontsize=12)
    axes[1].set_title('Review Length by Bias Status', fontsize=14, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/7_bias_vs_word_count.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 7_bias_vs_word_count.png")


def plot_8_agreement_vs_features(df, output_dir):
    """8. Agreement Rate vs Review Features"""
    if 'word_count' not in df.columns or 'rating' not in df.columns:
        print("⚠ Skipping: required columns not found")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Agreement vs Rating
    axes[0, 0].scatter(df['rating'], df['bias_agreement_rate'], alpha=0.6, s=50)
    axes[0, 0].set_xlabel('Rating', fontsize=12)
    axes[0, 0].set_ylabel('Bias Agreement Rate', fontsize=12)
    axes[0, 0].set_title('Agreement Rate vs Rating', fontsize=14, fontweight='bold')
    axes[0, 0].grid(alpha=0.3)
    
    # Agreement vs Word Count
    axes[0, 1].scatter(df['word_count'], df['bias_agreement_rate'], alpha=0.6, s=50, color='orange')
    axes[0, 1].set_xlabel('Word Count', fontsize=12)
    axes[0, 1].set_ylabel('Bias Agreement Rate', fontsize=12)
    axes[0, 1].set_title('Agreement Rate vs Review Length', fontsize=14, fontweight='bold')
    axes[0, 1].grid(alpha=0.3)
    
    # Agreement distribution by rating
    rating_groups = df.groupby('rating')['bias_agreement_rate'].mean()
    axes[1, 0].bar(rating_groups.index, rating_groups.values, color='steelblue')
    axes[1, 0].set_xlabel('Rating', fontsize=12)
    axes[1, 0].set_ylabel('Mean Agreement Rate', fontsize=12)
    axes[1, 0].set_title('Mean Agreement Rate by Rating', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticks(rating_groups.index)
    
    # Agreement distribution by bias status
    bias_groups = df.groupby('has_bias_voting_machine')['bias_agreement_rate'].mean()
    axes[1, 1].bar(['No Bias', 'Has Bias'], bias_groups.values, color=['#2ecc71', '#e74c3c'])
    axes[1, 1].set_ylabel('Mean Agreement Rate', fontsize=12)
    axes[1, 1].set_title('Mean Agreement Rate by Bias Status', fontsize=14, fontweight='bold')
    for i, v in enumerate(bias_groups.values):
        axes[1, 1].text(i, v + 0.01, f'{v:.2f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/8_agreement_vs_features.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 8_agreement_vs_features.png")


def plot_9_confusion_analysis(df, output_dir):
    """9. LLM Disagreement Analysis - Where do LLMs disagree?"""
    llm_cols = [col for col in df.columns if col.endswith('_shows_bias')]
    
    # Find reviews where LLMs disagree (not all 0 or all 1)
    df['all_same'] = df[llm_cols].apply(lambda x: len(set(x)) == 1, axis=1)
    df['disagreement'] = ~df['all_same']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Disagreement count
    disagreement_counts = df['disagreement'].value_counts()
    axes[0].pie(disagreement_counts.values, labels=['Agree', 'Disagree'], 
                autopct='%1.1f%%', colors=['#2ecc71', '#f39c12'], startangle=90)
    axes[0].set_title('LLM Agreement vs Disagreement', fontsize=14, fontweight='bold')
    
    # Disagreement by agreement rate
    axes[1].hist(df[df['disagreement']]['bias_agreement_rate'], bins=15, 
                 color='orange', edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Bias Agreement Rate', fontsize=12)
    axes[1].set_ylabel('Number of Reviews', fontsize=12)
    axes[1].set_title('Agreement Rate Distribution\n(For Disagreed Reviews)', 
                      fontsize=14, fontweight='bold')
    axes[1].axvline(0.5, color='red', linestyle='--', label='50% threshold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/9_confusion_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 9_confusion_analysis.png")


def plot_10_summary_dashboard(df, output_dir):
    """10. Summary Dashboard - Key metrics at a glance"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Overall bias rate
    ax1 = fig.add_subplot(gs[0, 0])
    bias_rate = df['has_bias_voting_machine'].mean() * 100
    ax1.text(0.5, 0.5, f'{bias_rate:.1f}%', ha='center', va='center', 
             fontsize=36, fontweight='bold', color='#e74c3c')
    ax1.text(0.5, 0.2, 'Bias Detection Rate', ha='center', va='center', 
             fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    
    # 2. Total reviews
    ax2 = fig.add_subplot(gs[0, 1])
    total = len(df)
    ax2.text(0.5, 0.5, f'{total}', ha='center', va='center', 
             fontsize=36, fontweight='bold', color='#3498db')
    ax2.text(0.5, 0.2, 'Total Reviews', ha='center', va='center', 
             fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    
    # 3. Number of LLMs
    ax3 = fig.add_subplot(gs[0, 2])
    llm_cols = [col for col in df.columns if col.endswith('_shows_bias')]
    n_llms = len(llm_cols)
    ax3.text(0.5, 0.5, f'{n_llms}', ha='center', va='center', 
             fontsize=36, fontweight='bold', color='#9b59b6')
    ax3.text(0.5, 0.2, 'Number of LLMs', ha='center', va='center', 
             fontsize=14, fontweight='bold')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    
    # 4. Mean agreement rate
    ax4 = fig.add_subplot(gs[1, 0])
    mean_agreement = df['bias_agreement_rate'].mean() * 100
    ax4.text(0.5, 0.5, f'{mean_agreement:.1f}%', ha='center', va='center', 
             fontsize=36, fontweight='bold', color='#f39c12')
    ax4.text(0.5, 0.2, 'Mean Agreement Rate', ha='center', va='center', 
             fontsize=14, fontweight='bold')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    
    # 5. LLM agreement distribution
    ax5 = fig.add_subplot(gs[1, 1:])
    agreement_dist = df['n_llms_with_bias'].value_counts().sort_index()
    ax5.bar(agreement_dist.index, agreement_dist.values, color='steelblue', width=0.6)
    ax5.set_xlabel('Number of LLMs Detecting Bias', fontsize=12)
    ax5.set_ylabel('Number of Reviews', fontsize=12)
    ax5.set_title('LLM Agreement Distribution', fontsize=14, fontweight='bold')
    ax5.set_xticks(range(6))
    for i, v in enumerate(agreement_dist.values):
        ax5.text(agreement_dist.index[i], v + 0.5, str(v), ha='center', fontweight='bold')
    
    # 6. Bias by rating
    ax6 = fig.add_subplot(gs[2, :])
    if 'rating' in df.columns:
        rating_bias = pd.crosstab(df['rating'], df['has_bias_voting_machine'])
        rating_bias_pct = rating_bias.div(rating_bias.sum(axis=1), axis=0) * 100
        rating_bias_pct.plot(kind='bar', ax=ax6, color=['#2ecc71', '#e74c3c'], width=0.8)
        ax6.set_xlabel('Rating', fontsize=12)
        ax6.set_ylabel('Percentage (%)', fontsize=12)
        ax6.set_title('Bias Detection Rate by Rating', fontsize=14, fontweight='bold')
        ax6.legend(['No Bias', 'Has Bias'], loc='upper right')
        ax6.set_xticklabels(ax6.get_xticklabels(), rotation=0)
    
    plt.suptitle('Bias Detection Voting Machine - Summary Dashboard', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(f"{output_dir}/10_summary_dashboard.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 10_summary_dashboard.png")


def main():
    parser = argparse.ArgumentParser(description="Generate visualization analyses for voting machine results")
    parser.add_argument("--input", required=True, help="Input CSV file path")
    parser.add_argument("--output_dir", default="plots", help="Output directory for plots")
    parser.add_argument("--all", action="store_true", help="Generate all plots")
    parser.add_argument("--plot", type=int, nargs="+", help="Generate specific plots (1-10)")
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = load_data(args.input)
    
    # Plot functions
    plots = {
        1: plot_1_bias_distribution,
        2: plot_2_llm_agreement,
        3: plot_3_llm_comparison,
        4: plot_4_llm_consensus_matrix,
        5: plot_5_bias_vs_rating,
        6: plot_6_bias_vs_sentiment,
        7: plot_7_bias_vs_word_count,
        8: plot_8_agreement_vs_features,
        9: plot_9_confusion_analysis,
        10: plot_10_summary_dashboard,
    }
    
    if args.all:
        print("Generating all plots...")
        for plot_num, plot_func in plots.items():
            try:
                plot_func(df, args.output_dir)
            except Exception as e:
                print(f"⚠ Error generating plot {plot_num}: {e}")
    elif args.plot:
        print(f"Generating plots: {args.plot}")
        for plot_num in args.plot:
            if plot_num in plots:
                try:
                    plots[plot_num](df, args.output_dir)
                except Exception as e:
                    print(f"⚠ Error generating plot {plot_num}: {e}")
            else:
                print(f"⚠ Invalid plot number: {plot_num}")
    else:
        print("Please specify --all or --plot <numbers>")
        print("Available plots: 1-10")
        print("\nPlot descriptions:")
        print("1. Overall bias distribution")
        print("2. LLM agreement analysis")
        print("3. Individual LLM performance comparison")
        print("4. LLM consensus matrix")
        print("5. Bias detection vs rating")
        print("6. Bias detection vs sentiment")
        print("7. Bias detection vs review length")
        print("8. Agreement rate vs review features")
        print("9. LLM disagreement analysis")
        print("10. Summary dashboard")
    
    print(f"\n✓ All plots saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()


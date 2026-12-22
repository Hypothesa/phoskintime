#!/usr/bin/env python3
"""
Identify 'Accumulator' proteins where predicted protein fold-change significantly
exceeds predicted mRNA fold-change.

This script reads the predicted fold changes of a run (``model_trajectories.csv``: the rows of type ``Protein`` and
``RNA``, column ``fc_pred``), takes the maximum per protein, and computes a coupling ratio:
    Ratio = Max_Protein_FC / (Max_RNA_FC + epsilon)

Proteins with a ratio > 100 (``--threshold``, default 100) are flagged as 'Accumulators', suggesting massive
protein abundance changes despite flat or low mRNA changes (e.g., due to
post-transcriptional regulation or high stability).

The result is printed (top 10 and the total count); no file is written.

Usage:

    pixi run phoskintime analyze accumulators --trajectories <run>/model_trajectories.csv

License: BSD-3-Clause
Author: Abhinav Mishra
"""

import argparse
import sys
from pathlib import Path
import pandas as pd


def parse_args(argv=None):
    """Parse command-line arguments.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        argparse.Namespace: ``trajectories`` and ``threshold``.
    """
    parser = argparse.ArgumentParser(
        description="Identify 'Accumulator' proteins (High Protein FC / Low RNA FC)."
    )
    parser.add_argument(
        "--trajectories",
        type=str,
        required=True,
        help="The run's model_trajectories.csv (columns type, protein, fc_pred; types Protein and RNA)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=100.0,
        help="The ratio threshold to define an accumulator (default: 100.0)."
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Command-line entry point: compute the per-protein ratio and print the accumulators.

    The peak ``fc_pred`` per protein is taken over the run's Protein and RNA rows; only proteins present in both are
    compared, with ``1e-6`` added to the mRNA peak.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Raises:
        SystemExit: With code 1 if the file or a required column is missing.
    """
    args = parse_args(argv)

    path = Path(args.trajectories)
    if not path.exists():
        print(f"Error: trajectory file not found at {path}", file=sys.stderr)
        sys.exit(1)
    print(f"Loading predictions from: {path}")
    df = pd.read_csv(path)
    required_cols = {'type', 'protein', 'fc_pred'}
    if not required_cols.issubset(df.columns):
        print(f"Error: trajectory file missing columns. Required: {required_cols}", file=sys.stderr)
        sys.exit(1)

    # The peak predicted fold change per protein (over the observation times) of each layer.
    max_p = df[df['type'] == 'Protein'].groupby('protein')['fc_pred'].max()
    max_r = df[df['type'] == 'RNA'].groupby('protein')['fc_pred'].max()

    # Align the two series to ensure we only compare proteins present in both datasets
    # inner join by default on the index (protein name)
    combined = pd.concat([max_p, max_r], axis=1, keys=['prot_max', 'rna_max'], join='inner')

    # Calculate the coupling ratio
    # Adding a small epsilon (1e-6) to the denominator to prevent DivisionByZero errors
    # if the max RNA fold-change is 0.
    combined['ratio'] = combined['prot_max'] / (combined['rna_max'] + 1e-6)

    # Filter for 'Accumulators' based on the threshold
    accumulators = combined[combined['ratio'] > args.threshold].sort_values(by='ratio', ascending=False)

    print("\n" + "=" * 60)
    print("🚨 Top 'Accumulator' Proteins (Massive Protein vs Flat mRNA)")
    print(f"   Threshold: Ratio > {args.threshold}")
    print("=" * 60)

    if accumulators.empty:
        print("No accumulators found exceeding the threshold.")
    else:
        print(accumulators[['prot_max', 'rna_max', 'ratio']].head(10).to_string())
        print("-" * 60)
        print(f"Total accumulators found: {len(accumulators)}")


if __name__ == "__main__":
    main()

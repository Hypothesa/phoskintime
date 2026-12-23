"""Per-site alpha/beta tables (LaTeX and CSV) from a KinOpt result workbook (``phoskintime analyze kinopt-tables``).

Entry points: ``main`` (command line), ``generate_tables``, ``save_tables`` and ``save_master_table``.
"""
import os
import pandas as pd
from pandas import MultiIndex, concat

from phoskintime.common.external_results import KINOPT, read_external_results
from phoskintime.config.logconf import setup_logger

logger = setup_logger(__name__)


def generate_tables(xlsx_file_path):
    """
    Generate hierarchical tables from the XLSX file containing alpha and beta values.

    The workbook is read through the KinOpt file contract (sheets "Alpha Values" and "Beta Values"). The loop groups
    the "Alpha Values" rows by a column named ``Protein``, which the contract does not require (it names the column
    ``Gene``); a workbook without a ``Protein`` column raises ``KeyError``.

    Args:
        xlsx_file_path (str): Path to the XLSX file containing alpha and beta values.

    Returns:
        list: One ``((protein, psite), table)`` tuple per protein and site, the table holding the formatted alpha
        values of the site's kinases and the beta values of those kinases under a two-level column index.
    """
    # Load alpha and beta values from the KinOpt result workbook (file contract:
    # phoskintime/common/external_results.py; raises with file/sheet/columns if malformed).
    workbook = read_external_results(xlsx_file_path, KINOPT, sheets=("Alpha Values", "Beta Values"))
    alpha_values = workbook.sheets["Alpha Values"]
    beta_values = workbook.sheets["Beta Values"]

    # Prepare the tables
    hierarchical_tables = []

    def format_float(value):
        """
        Custom formatter to remove trailing zeroes.

        Args:
            value (float): The value to format.
        Returns:
            str: The formatted string.
        """
        return f"{value:.2f}".rstrip('0').rstrip('.') if pd.notnull(value) else ""

    def merge_kinase_columns(alpha_pivot, beta_pivot):
        """
        Merge columns of kinases without duplicating names.

        Args:
            alpha_pivot (DataFrame): Pivot table for alpha values.
            beta_pivot (DataFrame): Pivot table for beta values.

        Returns:
            DataFrame: Merged DataFrame with unique kinase columns.
        """
        all_kinases = list(alpha_pivot.columns) + list(beta_pivot.columns)
        unique_kinases = sorted(set(all_kinases), key=all_kinases.index)

        merged_data = pd.DataFrame(index=alpha_pivot.index.union(beta_pivot.index), columns=unique_kinases)
        for kinase in unique_kinases:
            if kinase in alpha_pivot.columns:
                merged_data.loc[alpha_pivot.index, kinase] = alpha_pivot[kinase]
            if kinase in beta_pivot.columns:
                merged_data.loc[beta_pivot.columns, kinase] = beta_pivot[kinase].values

        return merged_data

    # the KinOpt file contract names the column "Gene" (phoskintime.common.external_results); older workbooks "Protein"
    if "Protein" not in alpha_values.columns:
        alpha_values = alpha_values.rename(columns={"Gene": "Protein"})

    for protein in alpha_values['Protein'].unique():
        protein_alpha = alpha_values[alpha_values['Protein'] == protein]
        protein_beta = beta_values[beta_values['Kinase'].isin(protein_alpha['Kinase'].unique())]

        for psite in protein_alpha['Psite'].unique():
            # Filter alpha and beta data for this specific psite
            alpha_data = protein_alpha[protein_alpha['Psite'] == psite]
            beta_data = protein_beta[protein_beta['Kinase'].isin(alpha_data['Kinase'].unique())]

            # Prepare alpha and beta pivot data
            alpha_pivot = alpha_data.pivot(index='Psite', columns='Kinase', values='Alpha')
            beta_pivot = beta_data.pivot(index='Kinase', columns='Psite', values='Beta')

            # Round alpha and beta values to 3 decimal places and format
            alpha_pivot = alpha_pivot.map(format_float)
            beta_pivot = beta_pivot.map(format_float)

            # Combine alpha and beta with hierarchical levels: add latex symbol
            alpha_pivot.columns = MultiIndex.from_product([['$\\alpha$'], alpha_pivot.columns], names=['', 'Kinase'])
            beta_pivot = beta_pivot.T  # Transpose beta for matching structure
            beta_pivot.columns = MultiIndex.from_product([['$\\beta$'], beta_pivot.columns], names=['', 'Kinase'])

            # # Combine alpha and beta with hierarchical levels: DONT add latex symbol
            # alpha_pivot.columns = MultiIndex.from_product([[''], alpha_pivot.columns], names=['', 'Kinase'])
            # beta_pivot = beta_pivot.T  # Transpose beta for matching structure
            # beta_pivot.columns = MultiIndex.from_product([[''], beta_pivot.columns], names=['', 'Kinase'])

            # Concatenate alpha and beta tables
            hierarchical_table = concat([alpha_pivot, beta_pivot], axis=1)
            hierarchical_table = hierarchical_table.where(pd.notnull(hierarchical_table),
                                                          "")  # Replace NaN with empty strings
            # Rename 'Psite' to 'Site' and replace underscores with \_
            hierarchical_table.index = hierarchical_table.index.map(lambda x: str(x).replace('_', '\\_'))
            hierarchical_table.index.rename('Site', inplace=True)
            hierarchical_tables.append(((protein, psite), hierarchical_table))

    return hierarchical_tables


def save_tables(tables, output_dir):
    """
    Save the generated tables as LaTeX and CSV files.

    Args:
        tables (list): List of tuples containing protein, psite, and the corresponding table.
        output_dir (str): Directory to save the LaTeX and CSV files.
    """
    for (protein, psite), table in tables:
        base_filename = f"{output_dir}/{protein}_{psite.replace(':', '_')}"
        # Save as LaTeX
        with open(f"{base_filename}.tex", "w") as tex_file:
            tex_file.write(table.to_latex(multicolumn=True, multirow=True, escape=False))
        # Save as CSV
        table.to_csv(f"{base_filename}.csv")


def save_master_table(folder="latex", output_file="latex/all_tables.tex"):
    """
    Save a master LaTeX file that includes all individual LaTeX files from the specified folder.

    Args:
        folder (str): The folder containing the individual LaTeX files.
        output_file (str): The name of the master LaTeX file to be created.
    """
    files = sorted([f for f in os.listdir(folder) if f.endswith(".tex")])

    # Write a LaTeX file that includes all these files
    with open(output_file, "w") as out:
        out.write("% This file is auto-generated\n")
        for file in files:
            out.write(f"\\input{{{folder}/{file}}}\n")

    print(f"Generated {output_file} with {len(files)} entries.")


def main(argv=None) -> int:
    """`phoskintime analyze kinopt-tables`: per-site LaTeX/CSV alpha/beta tables from a KinOpt workbook.

    Writes ``<outdir>/<protein>_<psite>.tex`` and ``.csv`` per table, then ``master.tex`` (in the current directory)
    including the ``.tex`` files of ``<outdir>``.

    Args:
        argv (list[str] | None): Arguments (``xlsx``, ``--outdir``); ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Write per-site LaTeX/CSV alpha/beta tables from a KinOpt result workbook.")
    parser.add_argument("xlsx", help="KinOpt result workbook (kinopt_results.xlsx) produced by the KinOpt tool.")
    parser.add_argument("--outdir", default="results",
                        help="Output directory (default: results, in the working directory).")
    cli_args = parser.parse_args(argv)

    # Define the input and output paths
    xlsx_file_path = cli_args.xlsx
    output_dir = cli_args.outdir

    # Generate hierarchical tables
    tables = generate_tables(xlsx_file_path)

    # Log the generated tables
    for (protein, psite), table in tables:
        logger.info(f"Protein: {protein}, Phosphorylation: {psite}")
        logger.info(table)

    # Save tables as LaTeX and CSV
    save_tables(tables, output_dir)

    # Save a master LaTeX file that includes all individual LaTeX files
    save_master_table(str(output_dir), "master.tex")

    logger.info(f"LaTeX and CSV tables have been saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

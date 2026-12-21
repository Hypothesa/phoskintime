"""Preprocessing of the raw inputs into input1-4 (``pixi run phoskintime prep``, i.e. ``python -m phoskintime.processing.cleanup``).

Reads the raw files from ``processing/raw/`` (CollecTRI.csv, input2.csv, MS_Gaussian_updated_09032023.csv,
Rout_LimmaTable.csv), writes input1.csv (phosphosite/protein time series, fold changes 2**log2), input1_wstd.csv
(with standard deviations), input3.csv (mRNA time series, fold changes) and input4.csv (TF -> mRNA edges), maps gene
ids to symbols with MyGene.info (network access), then moves input1-4 to ``<repo>/data/``. Importing the module
changes the working directory to ``processing/`` (``os.chdir``); the intermediate files are written there.

The time columns of input1 and input3 are named by their time in minutes (KNOWN_ISSUES N37): the MS file's
``unit_time`` 0, 1, ... is the i-th time of ``[networkmodel.timepoints] protein`` of the project's config.toml
(``ms_times``), and an RNA contrast's time is read from its name (``Min4vsCtrl`` 4, ``Hr16vsCtrl`` 960;
``contrast_minutes``). input1_wstd.csv names its standard deviations ``<time>_std``.

Steps (run in this order by ``__main__``): ``process_collecttri``, ``process_msgauss``, ``process_msgauss_std``,
``process_routlimma``, ``update_gene_symbols`` and ``move_processed_files``.

See Also:
    - [CollecTRI](https://github.com/saezlab/CollecTRI) ([Müller-Dott et al. 2023](https://doi.org/10.1093/nar/gkad841)):
      [docs](https://github.com/saezlab/CollecTRI#readme)
    - [MyGene.info (mygene)](https://github.com/biothings/mygene.py) ([Xin et al. 2016](https://doi.org/10.1186/s13059-016-0953-9)):
      [docs](https://docs.mygene.info/projects/mygene-py/en/latest/)
"""
import os
import re
import shutil
import pandas as pd
import numpy as np
import mygene, os, concurrent.futures
import progressbar
from pathlib import Path
from phoskintime.config.logconf import setup_logger
from phoskintime.networkmodel.data.time_columns import format_time

logger = setup_logger()

ROOT = Path(__file__).resolve().parents[2]  # the repository root (the folder holding the phoskintime package)
BASE = ROOT / "processing"  # the data folder of preprocessing (git-ignored inputs and intermediates; not the code)
BASE.mkdir(parents=True, exist_ok=True)
os.chdir(BASE)

# Directory where the raw data files should be located
base_dir = BASE / "raw"


def process_collecttri():
    """
    Processes the CollecTRI file to clean and filter mRNA-TF interactions.
    Removes complex interactions, filters by target genes, and saves the result.

    Reads ``raw/CollecTRI.csv`` and ``raw/input2.csv``; keeps ``Source``/``Target`` gene-symbol pairs whose target is
    a ``GeneID`` of input2.csv, writes them to ``input4.csv`` and copies input2.csv to the working directory.
    """

    # Load CollecTRI.csv and keep only the source and target columns
    df = pd.read_csv(os.path.join(base_dir, "CollecTRI.csv"))

    # Remove thr rows that starts with 'COMPLEX' in the source column
    # Model doesn't support complex interactions, ony single mRNA
    df = df[~df['source'].str.startswith('COMPLEX')]

    df_readable = df[['source_genesymbol', 'target_genesymbol']].rename(
        columns={'source_genesymbol': 'Source', 'target_genesymbol': 'Target'}
    )
    # Remove rows with NaN, empty strings or whitespace, and drop duplicates
    df_readable = df_readable.dropna()
    df_readable = df_readable[df_readable['Source'].str.strip() != '']
    df_readable = df_readable[df_readable['Target'].str.strip() != '']
    df_readable = df_readable.drop_duplicates()

    # Load phospho-kinase interaction data and search CollectTRI for same TFs
    df_genes = pd.read_csv(os.path.join(base_dir, "input2.csv"))
    df_genes = df_genes[['GeneID']].rename(columns={'GeneID': 'Target'})
    df_genes = df_genes.dropna()
    df_genes = df_genes[df_genes['Target'].str.strip() != '']
    df_genes = df_genes.drop_duplicates()

    # Keep only interactions where Target (mRNAs) is present in input2.csv
    df_readable = df_readable[df_readable['Target'].isin(df_genes['Target'])]

    # Save the cleaned mRNA - TFs interactions to input4.csv
    df_readable.to_csv("input4.csv", index=False)

    # Copy the input2.csv file to the current directory using shutil
    shutil.copy(os.path.join(base_dir, "input2.csv"), "input2.csv")

    logger.info("Saved TF-mRNA interactions to input4.csv")


def format_site(site):
    """
    Formats a phosphorylation site string.

    If the input is NaN or an empty string, returns an empty string.
    If the input contains an underscore ('_'), splits the string into two parts,
    converts the first part to uppercase, and appends the second part unchanged.
    Otherwise, converts the entire string to uppercase.

    Args:
        site (str): The phosphorylation site string to format.

    Returns:
        str: The formatted phosphorylation site string.
    """
    if pd.isna(site) or site == '':
        return ''
    if '_' in site:
        before, after = site.split('_', 1)
        return before.upper() + '_' + after
    else:
        return site.upper()


def ms_times(n: int) -> list[float]:
    """Minutes of the MS file's ``unit_time`` 0..n-1: the protein grid of the project's config.toml
    (``[networkmodel.timepoints] protein``), which must have ``n`` points.

    Raises:
        ValueError: No config, or a grid of another length.
    """
    import tomllib

    from phoskintime.config_loader import find_config

    conf = find_config(ROOT)
    if conf is None:
        raise ValueError(f"no config.toml under {ROOT}: the MS times come from [networkmodel.timepoints] protein")
    with open(conf, "rb") as fh:
        grid = ((tomllib.load(fh).get("networkmodel") or {}).get("timepoints") or {}).get("protein") or []
    if len(grid) != n:
        raise ValueError(f"the MS file has {n} unit_time values, the protein grid of {conf} {len(grid)} times")
    return [float(t) for t in grid]


def contrast_minutes(name: str) -> float:
    """The time of an RNA contrast from its name: ``Min15vsCtrl`` 15, ``Hr2vsCtrl`` 120 (minutes).

    Raises:
        ValueError: A name without Min<n> or Hr<n>.
    """
    m = re.match(r"^(Min|Hr)(\d+(?:\.\d+)?)vs", str(name))
    if not m:
        raise ValueError(f"not a time contrast: {name!r}")
    return float(m.group(2)) * (60.0 if m.group(1) == "Hr" else 1.0)


def process_msgauss():
    """
    Processes the MS Gaussian data file to generate time series data.

    Reads ``raw/MS_Gaussian_updated_09032023.csv``, converts ``predict_mean`` to ``2**predict_mean``, pivots to one
    row per (GeneID, Psite) with the 14 ``unit_time`` values as columns named by their time (``ms_times``), formats
    the sites with
    ``format_site`` and writes ``input1.csv``, keeping rows whose site starts with ``Y_``, ``S_`` or ``T_`` or is
    empty.
    """

    # Load the MS_Gaussian file
    df = pd.read_csv(os.path.join(base_dir, "MS_Gaussian_updated_09032023.csv"))

    df['Psite'] = df['site'].fillna('').astype(str)

    # Compute 2^(predict_mean) - FC
    df['predict_trans'] = 2 ** df['predict_mean']

    # log2FC
    # df['predict_trans'] = df['predict_mean']

    # Pivot so that each (GeneID, Psite) pair has time series values per unit_time (0-13)
    pivot_df = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans',
        aggfunc='first'
    ).reset_index()

    # Name the time columns by their time in minutes (N37) and format the Psite column
    levels = sorted(df['unit_time'].unique())
    new_names = {u: format_time(t) for u, t in zip(levels, ms_times(len(levels)))}
    pivot_df = pivot_df.rename(columns=new_names)
    pivot_df['Psite'] = pivot_df['Psite'].apply(format_site)

    # Save the cleaned time series to input1.csv
    pivot_df.to_csv("input1.csv", index=False)

    # Filter to keep only rows where 'Psite' starts with Y_, S_, T_, or is empty
    kinopt_df = pivot_df[
        pivot_df['Psite'].str.startswith(('Y_', 'S_', 'T_')) | (pivot_df['Psite'] == '')]

    # Save the filtered time series to input1.csv
    kinopt_df.to_csv("input1.csv", index=False)

    logger.info("Saved MS Gaussian (predict_mean) time series to input1.csv")


def process_msgauss_std():
    """
    Processes the MS Gaussian data file to compute transformed means and standard deviations.
    """
    df = pd.read_csv(os.path.join(base_dir, "MS_Gaussian_updated_09032023.csv"))
    df['Psite'] = df['site'].fillna('').astype(str)

    # FC
    df['predict_trans'] = 2 ** df['predict_mean']

    # log2FC
    # df['predict_trans'] = df['predict_mean']

    # Error propagation: sigma_y = 2^(x) * ln(2) * sigma_x
    df['predict_trans_std'] = df['predict_trans'] * np.log(2) * df['predict_std']

    # Pivot for the transformed means
    pivot_trans = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans',
        aggfunc='first'
    ).reset_index()

    levels = sorted(df['unit_time'].unique())
    names = {u: format_time(t) for u, t in zip(levels, ms_times(len(levels)))}  # N37: named by the time
    pivot_trans = pivot_trans.rename(columns=names)

    # Pivot for the transformed standard deviations
    pivot_std = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans_std',
        aggfunc='first'
    ).reset_index()
    pivot_std = pivot_std.rename(columns={u: f'{n}_std' for u, n in names.items()})

    # Merge the two pivot tables and format Psite
    result = pd.merge(pivot_trans, pivot_std, on=['GeneID', 'Psite'])
    result['Psite'] = result['Psite'].apply(format_site)

    # Filter to keep only rows where 'Psite' starts with Y_, S_, T_, or is empty
    result = result[result['Psite'].str.startswith(('Y_', 'S_', 'T_')) | (result['Psite'] == '')]

    # Save to input1_wstd.csv
    result.to_csv("input1_wstd.csv", index=False)

    logger.info("Saved MS Gaussian time-series with standard deviations to input1_wstd.csv")


def process_routlimma():
    """
    Processes the Rout Limma table to generate time series data for mRNA.

    Reads ``raw/Rout_LimmaTable.csv``, keeps the nine contrasts 4 min to 16 h against control as columns named by
    their time in minutes (``contrast_minutes``: 4 ... 960), converts them with ``2**value`` and writes
    ``input3.csv``.
    """

    # Load Rout_LimmaTable.csv and select desired columns
    df = pd.read_csv(os.path.join(base_dir, "Rout_LimmaTable.csv"))
    selected_cols = [
        'GeneID',
        'Min4vsCtrl', 'Min8vsCtrl', 'Min15vsCtrl', 'Min30vsCtrl',
        'Hr1vsCtrl', 'Hr2vsCtrl', 'Hr4vsCtrl', 'Hr8vsCtrl', 'Hr16vsCtrl'
    ]
    df_new = df[selected_cols]

    # Name the contrast columns by their time in minutes (N37)
    rename_mapping = {c: format_time(contrast_minutes(c)) for c in selected_cols[1:]}
    df_new = df_new.rename(columns=rename_mapping)

    # Convert each time column as 2^(value)
    for col in rename_mapping.values():
        # FC
        df_new[col] = 2 ** df_new[col]

        # log2FC
        # df_new[col] = df_new[col]

    # Save the resulting time series to input3.csv
    df_new.to_csv("input3.csv", index=False)

    logger.info("Saved Rout Limma time series - mRNA to input3.csv")


def update_gene_symbols(filename):
    """
    Updates the GeneID column in a CSV file by mapping GeneIDs to gene/protein symbols.

    Queries MyGene.info (human; scopes ensembl.gene, entrezgene, symbol); ids without a hit are kept unchanged.
    The file is overwritten.

    Args:
        filename (str): The path to the CSV file to be updated. The file must contain a 'GeneID' column.
    """
    df = pd.read_csv(filename)
    df['GeneID'] = df['GeneID']
    unique_gene_ids = list(df["GeneID"].unique())

    # Initialize MyGeneInfo client and query in bulk.
    mg = mygene.MyGeneInfo()
    query_results = mg.querymany(unique_gene_ids,
                                 scopes='ensembl.gene,entrezgene,symbol',
                                 species='human',
                                 as_dataframe=True)

    # Filter out not found results if available.
    if 'notfound' in query_results.columns:
        query_results = query_results[query_results['notfound'] != True]

    # Build the mapping dictionary from queried GeneIDs to gene symbols.
    mapping = query_results['symbol'].to_dict()

    def map_geneid(geneid):
        """
        Maps a single GeneID to its corresponding gene/protein symbol.

        Args:
            geneid (str): The GeneID to be mapped.

        Returns:
            str: The corresponding gene/protein symbol if found, otherwise the original GeneID.
        """
        return mapping.get(str(geneid), geneid)

    # The mapping is a dictionary lookup per row: the bar is over a known number of rows, so progressbar2 wraps
    # the iterator of the pool directly (`max_value` is the row count). `redirect_stdout` keeps anything printed
    # while the bar is live above it instead of through it.
    with concurrent.futures.ThreadPoolExecutor() as executor:
        with progressbar.ProgressBar(max_value=len(df["GeneID"]), prefix=f"{Path(filename).name} ",
                                     redirect_stdout=True) as bar:
            results = []
            for value in executor.map(map_geneid, df["GeneID"]):
                results.append(value)
                bar.increment()

    df["GeneID"] = results
    df.to_csv(filename, index=False)
    logger.info(f"Updated gene symbols in {filename}")


# Processed inputs end up in <repo>/data/ (git-ignored). They are the inputs of the
# PhosKinTime models and of the external KinOpt/TFOpt tools.
DATA_DIR = ROOT / "data"
PROCESSED_FILES = ("input1.csv", "input2.csv", "input3.csv", "input4.csv")


def move_processed_files():
    """
    Moves the processed input files (input1-4) from processing/ into `<repo>/data/`.

    A file is removed from processing/ only after it was copied; missing files are logged and skipped.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    copied_files = set()

    for f in PROCESSED_FILES:
        src = BASE / f
        dst = DATA_DIR / f
        if src.exists():
            shutil.copy(src, dst)
            copied_files.add(f)
            logger.info(f"Copied {f} to {DATA_DIR}")
        else:
            logger.info(f"{f} not found in {BASE}.")

    # Remove only the files that were successfully copied
    for f in copied_files:
        src = BASE / f
        if src.exists():
            os.remove(src)
            logger.info(f"Removed {f} from {BASE}")


if __name__ == "__main__":

    # 1. Process CollectTRI - TF interactions with mRNA
    process_collecttri()

    # 2. Process MS Gaussian - Time series data with proteins and its phosphorylation sites
    process_msgauss()

    # 3. Process MS Gaussian to keep standard deviation data for each time point
    # Possible Usage: Plotting error bars, error propagation, etc.
    process_msgauss_std()

    # 4. Process Rout Limma - Time series data mRNA
    process_routlimma()

    # List of files to update
    # (all except input2.csv and input4.csv) - has symbols already
    replace_ID_to_Symbol = [
        "input1.csv",
        "input1_wstd.csv",
        "input3.csv"
    ]

    # 5. Update gene symbols in the specified files
    for file in replace_ID_to_Symbol:
        update_gene_symbols(file)

    # 6. Move processed files to <repo>/data/
    # input2.csv (kinase-substrate table) is not generated here: put it in processing/
    # before running, or directly in data/.
    move_processed_files()

    # 7. Print clickable hyperlinks for the output files
    logger.info("\n[Output Files in data/]")
    for f in PROCESSED_FILES:
        fpath = DATA_DIR / f
        if fpath.exists():
            logger.info(f"  {fpath.as_uri()}")

""" 
These IDs, cannot be converted to Symbols in MS Gaussian:

4 input query terms found no hit:	['55747', '283331', '729269', '100133171']   
 
Latest:

6 input query terms found no hit:       ['55747', '283331', '377711', '649055', '729269', '100133171']
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VGAE-GAT-based gene prioritization from a STRING-derived PPI network.

This script integrates DEG-derived node features with PPI-network topology
using a variational graph autoencoder with a graph attention network encoder
(VGAE-GAT). After unsupervised training, first-layer attention coefficients
are combined with a differential-expression evidence score to prioritize
candidate genes.

Default input files
-------------------
1. node_features.xlsx
   Required columns:
   - gene_symbol
   - log2FC
   - adjusted_pvalue
   - expression

2. ppi_edges.xlsx
   Required columns:
   - source
   - target

Default output files
--------------------
1. GAT_Results_Table.csv
2. GAT_Network_Edges.csv
3. Training_Loss.csv

Scoring rule
------------
For each directed message-passing edge i -> j:

    contribution(i -> j) = alpha_(j <- i) * bio_score(j)

The final score of gene i is the sum of contributions over its outgoing
message-passing edges. Self-loop attention coefficients are excluded from
the final scoring step.

Notes
-----
- The analysis is performed on CPU by default for portability.
- A fixed random seed is used to improve reproducibility.
- The scoring algorithm is kept consistent with the manuscript workflow.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, VGAE
from torch_geometric.utils import coalesce, to_undirected


# ---------------------------------------------------------------------
# Default column names
# ---------------------------------------------------------------------
COL_GENE = "gene_symbol"
COL_LOG2FC = "log2FC"
COL_ADJP = "adjusted_pvalue"
COL_EXPR = "expression"
COL_SOURCE = "source"
COL_TARGET = "target"


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_random_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------
def minmax_normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize a pandas Series to the interval [0, 1]."""
    min_val = float(series.min())
    max_val = float(series.max())

    if np.isclose(max_val, min_val):
        return pd.Series(
            np.ones(len(series), dtype=float),
            index=series.index,
        )

    return (series - min_val) / (max_val - min_val)


def read_table(path: Path) -> pd.DataFrame:
    """Read an Excel or CSV/TSV table based on its file extension."""
    suffix = path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")

    raise ValueError(
        f"Unsupported file format: {path.suffix}. "
        "Use .xlsx, .xls, .csv, .tsv, or .txt."
    )


def validate_input_columns(
    df_nodes: pd.DataFrame,
    df_edges: pd.DataFrame,
) -> None:
    """Check whether all required columns are present."""
    required_node_cols = [
        COL_GENE,
        COL_LOG2FC,
        COL_ADJP,
        COL_EXPR,
    ]
    required_edge_cols = [COL_SOURCE, COL_TARGET]

    missing_node_cols = [
        col for col in required_node_cols if col not in df_nodes.columns
    ]
    missing_edge_cols = [
        col for col in required_edge_cols if col not in df_edges.columns
    ]

    if missing_node_cols:
        raise ValueError(
            f"Missing required columns in node file: {missing_node_cols}"
        )

    if missing_edge_cols:
        raise ValueError(
            f"Missing required columns in edge file: {missing_edge_cols}"
        )


def clean_gene_column(series: pd.Series) -> pd.Series:
    """Standardize gene identifiers and convert invalid values to missing."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "NaN": pd.NA,
            "None": pd.NA,
            "<NA>": pd.NA,
        }
    )
    return cleaned


def preprocess_nodes(df_nodes: pd.DataFrame) -> pd.DataFrame:
    """
    Clean node data and calculate transformed features and bio_score.

    DEGs are assumed to have been filtered before this script using the
    thresholds specified in the manuscript.
    """
    df_nodes = df_nodes.copy()
    df_nodes[COL_GENE] = clean_gene_column(df_nodes[COL_GENE])

    for column in [COL_LOG2FC, COL_ADJP, COL_EXPR]:
        df_nodes[column] = pd.to_numeric(
            df_nodes[column],
            errors="coerce",
        )

    df_nodes = df_nodes.replace([np.inf, -np.inf], np.nan)
    df_nodes = df_nodes.dropna(
        subset=[COL_GENE, COL_LOG2FC, COL_ADJP, COL_EXPR]
    ).copy()

    if df_nodes.empty:
        raise ValueError(
            "No valid nodes remained after cleaning the node-feature table."
        )

    duplicated_genes = df_nodes.loc[
        df_nodes[COL_GENE].duplicated(keep=False),
        COL_GENE,
    ].unique()

    if len(duplicated_genes) > 0:
        preview = ", ".join(map(str, duplicated_genes[:10]))
        raise ValueError(
            "Duplicated gene symbols were detected in the node file. "
            "Please collapse duplicated genes before running the analysis. "
            f"Examples: {preview}"
        )

    invalid_p = (
        (df_nodes[COL_ADJP] < 0)
        | (df_nodes[COL_ADJP] > 1)
    )
    if invalid_p.any():
        raise ValueError(
            "adjusted_pvalue must be between 0 and 1."
        )

    # Constrain very small adjusted P values before logarithmic transformation.
    df_nodes["neg_log10_adj_p"] = -np.log10(
        df_nodes[COL_ADJP].clip(lower=1e-300)
    )

    # Differential-expression evidence score.
    df_nodes["abs_log2FC"] = df_nodes[COL_LOG2FC].abs()
    fc_score = minmax_normalize(df_nodes["abs_log2FC"])
    p_score = minmax_normalize(df_nodes["neg_log10_adj_p"])
    df_nodes["bio_score"] = (fc_score + p_score) / 2.0

    # Reset the index so that row positions correspond exactly to node indices.
    return df_nodes.reset_index(drop=True)


def preprocess_edges(
    df_edges: pd.DataFrame,
    valid_genes: set[str],
) -> pd.DataFrame:
    """Clean PPI edges and retain interactions between valid DEG nodes."""
    df_edges = df_edges.copy()
    df_edges[COL_SOURCE] = clean_gene_column(df_edges[COL_SOURCE])
    df_edges[COL_TARGET] = clean_gene_column(df_edges[COL_TARGET])

    df_edges = df_edges.dropna(
        subset=[COL_SOURCE, COL_TARGET]
    ).copy()

    df_edges = df_edges[
        df_edges[COL_SOURCE].isin(valid_genes)
        & df_edges[COL_TARGET].isin(valid_genes)
    ].copy()

    # Remove explicit self-interactions from the imported PPI table.
    # GATConv adds self-loops internally during message passing.
    df_edges = df_edges[
        df_edges[COL_SOURCE] != df_edges[COL_TARGET]
    ].copy()

    # Remove duplicated imported interactions before tensor construction.
    df_edges = df_edges.drop_duplicates(
        subset=[COL_SOURCE, COL_TARGET]
    ).reset_index(drop=True)

    if df_edges.empty:
        raise ValueError(
            "No valid PPI edges remained after filtering by the DEG list."
        )

    return df_edges


def build_graph(
    df_nodes: pd.DataFrame,
    df_edges: pd.DataFrame,
) -> Tuple[Data, dict[int, str]]:
    """Construct the undirected PyTorch Geometric graph."""
    gene_to_index = {
        gene: index
        for index, gene in enumerate(df_nodes[COL_GENE].tolist())
    }
    index_to_gene = {
        index: gene
        for gene, index in gene_to_index.items()
    }

    edge_source = [
        gene_to_index[gene]
        for gene in df_edges[COL_SOURCE]
    ]
    edge_target = [
        gene_to_index[gene]
        for gene in df_edges[COL_TARGET]
    ]

    edge_index = torch.tensor(
        [edge_source, edge_target],
        dtype=torch.long,
    )

    # Represent each undirected PPI as two reciprocal directed edges.
    edge_index = to_undirected(
        edge_index,
        num_nodes=len(df_nodes),
    )
    edge_index = coalesce(
        edge_index,
        num_nodes=len(df_nodes),
    )

    feature_columns = [
        COL_LOG2FC,
        "neg_log10_adj_p",
        COL_EXPR,
    ]
    feature_data = df_nodes[feature_columns].to_numpy(dtype=float)

    scaler = StandardScaler()
    x = scaler.fit_transform(feature_data)
    x = torch.tensor(x, dtype=torch.float32)

    data = Data(
        x=x,
        edge_index=edge_index,
        num_nodes=len(df_nodes),
    )

    return data, index_to_gene


# ---------------------------------------------------------------------
# GAT encoder
# ---------------------------------------------------------------------
class GATEncoder(torch.nn.Module):
    """GAT encoder used by the variational graph autoencoder."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.conv1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            dropout=dropout,
        )

        self.conv_mu = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )

        self.conv_logstd = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.conv1(x, edge_index).relu()
        mu = self.conv_mu(hidden, edge_index)
        logstd = self.conv_logstd(hidden, edge_index)
        return mu, logstd


# ---------------------------------------------------------------------
# Training and scoring
# ---------------------------------------------------------------------
def train_model(
    data: Data,
    hidden_channels: int,
    out_channels: int,
    heads: int,
    dropout: float,
    learning_rate: float,
    epochs: int,
    verbose_every: int,
) -> Tuple[VGAE, pd.DataFrame]:
    """Train the VGAE-GAT model and return the loss history."""
    encoder = GATEncoder(
        in_channels=data.num_features,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        heads=heads,
        dropout=dropout,
    )

    model = VGAE(encoder)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    history = []

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        z = model.encode(
            data.x,
            data.edge_index,
        )

        recon_loss = model.recon_loss(
            z,
            data.edge_index,
        )
        kl_loss = model.kl_loss() / data.num_nodes
        total_loss = recon_loss + kl_loss

        total_loss.backward()
        optimizer.step()

        history.append(
            {
                "epoch": epoch,
                "reconstruction_loss": float(recon_loss.detach()),
                "kl_loss": float(kl_loss.detach()),
                "total_loss": float(total_loss.detach()),
            }
        )

        if verbose_every > 0 and (
            epoch == 1
            or epoch == epochs
            or epoch % verbose_every == 0
        ):
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"total_loss={float(total_loss.detach()):.6f} | "
                f"recon_loss={float(recon_loss.detach()):.6f} | "
                f"kl_loss={float(kl_loss.detach()):.6f}"
            )

    return model, pd.DataFrame(history)


def calculate_attention_scores(
    model: VGAE,
    data: Data,
    df_nodes: pd.DataFrame,
    index_to_gene: dict[int, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract first-layer attention coefficients and calculate gene scores.

    Self-loop coefficients are removed after attention extraction, consistent
    with the original manuscript workflow. Remaining attention coefficients
    are not re-normalized.
    """
    model.eval()

    with torch.no_grad():
        _, attention_output = model.encoder.conv1(
            data.x,
            data.edge_index,
            return_attention_weights=True,
        )

    edge_index_with_loops, alpha = attention_output

    # Mean attention coefficient across heads.
    alpha_mean = alpha.mean(dim=1)

    # Exclude self-loop attention coefficients from final scoring.
    non_self_mask = (
        edge_index_with_loops[0]
        != edge_index_with_loops[1]
    )
    final_sources = edge_index_with_loops[0][non_self_mask]
    final_targets = edge_index_with_loops[1][non_self_mask]
    final_weights = alpha_mean[non_self_mask]

    bio_score_tensor = torch.tensor(
        df_nodes["bio_score"].to_numpy(dtype=float),
        dtype=torch.float32,
    )

    # contribution(i -> j) = alpha_(j <- i) * bio_score(j)
    edge_contribution = (
        final_weights
        * bio_score_tensor[final_targets]
    )

    node_scores = torch.zeros(
        data.num_nodes,
        dtype=torch.float32,
    )
    node_scores.index_add_(
        0,
        final_sources,
        edge_contribution,
    )

    node_results = df_nodes.copy()
    node_results["GAT_Score"] = node_scores.cpu().numpy()
    node_results = node_results.sort_values(
        by="GAT_Score",
        ascending=False,
    ).reset_index(drop=True)
    node_results.insert(
        0,
        "Rank",
        np.arange(1, len(node_results) + 1),
    )

    edge_results = pd.DataFrame(
        {
            "source": [
                index_to_gene[int(index)]
                for index in final_sources.cpu()
            ],
            "target": [
                index_to_gene[int(index)]
                for index in final_targets.cpu()
            ],
            "attention_weight": final_weights.cpu().numpy(),
            "target_bio_score": (
                bio_score_tensor[final_targets].cpu().numpy()
            ),
            "edge_contribution": edge_contribution.cpu().numpy(),
        }
    )

    return node_results, edge_results


# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Prioritize candidate genes using a VGAE-GAT model "
            "and a STRING-derived DEG PPI network."
        )
    )

    parser.add_argument(
        "--node-file",
        type=Path,
        default=Path("node_features.xlsx"),
        help=(
            "Node-feature table. Default: node_features.xlsx"
        ),
    )
    parser.add_argument(
        "--edge-file",
        type=Path,
        default=Path("ppi_edges.xlsx"),
        help=(
            "PPI edge table. Default: ppi_edges.xlsx"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory. Default: current directory",
    )
    parser.add_argument(
        "--hidden-channels",
        type=int,
        default=16,
        help="Output channels per head in the first GAT layer. Default: 16",
    )
    parser.add_argument(
        "--latent-channels",
        type=int,
        default=8,
        help="Latent representation dimension. Default: 8",
    )
    parser.add_argument(
        "--heads",
        type=int,
        default=2,
        help="Number of attention heads in the first GAT layer. Default: 2",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Adam learning rate. Default: 0.01",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of training epochs. Default: 200",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate in GAT layers. Default: 0.2",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )
    parser.add_argument(
        "--verbose-every",
        type=int,
        default=20,
        help=(
            "Print loss every N epochs. Use 0 to disable. Default: 20"
        ),
    )

    return parser.parse_args()


def validate_hyperparameters(args: argparse.Namespace) -> None:
    """Validate command-line hyperparameters."""
    if args.hidden_channels <= 0:
        raise ValueError("--hidden-channels must be greater than 0.")

    if args.latent_channels <= 0:
        raise ValueError("--latent-channels must be greater than 0.")

    if args.heads <= 0:
        raise ValueError("--heads must be greater than 0.")

    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be greater than 0.")

    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than 0.")

    if not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in the interval [0, 1).")

    if args.verbose_every < 0:
        raise ValueError("--verbose-every must be 0 or greater.")


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def main() -> None:
    """Run the complete VGAE-GAT gene-prioritization workflow."""
    args = parse_arguments()
    validate_hyperparameters(args)
    set_random_seed(args.seed)

    if not args.node_file.exists():
        raise FileNotFoundError(
            f"Node-feature file not found: {args.node_file}"
        )

    if not args.edge_file.exists():
        raise FileNotFoundError(
            f"PPI edge file not found: {args.edge_file}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Reading input files...")
    df_nodes = read_table(args.node_file)
    df_edges = read_table(args.edge_file)

    validate_input_columns(
        df_nodes,
        df_edges,
    )

    df_nodes = preprocess_nodes(df_nodes)
    df_edges = preprocess_edges(
        df_edges,
        valid_genes=set(df_nodes[COL_GENE]),
    )

    data, index_to_gene = build_graph(
        df_nodes,
        df_edges,
    )

    connected_node_indices = torch.unique(data.edge_index)
    isolated_node_count = (
        data.num_nodes
        - int(connected_node_indices.numel())
    )

    print(f"Number of DEG nodes: {data.num_nodes}")
    print(
        "Number of directed message-passing edges: "
        f"{data.edge_index.size(1)}"
    )
    print(
        "Number of undirected PPI interactions: "
        f"{data.edge_index.size(1) // 2}"
    )
    print(f"Number of isolated DEG nodes: {isolated_node_count}")
    print(f"Random seed: {args.seed}")

    print("Training VGAE-GAT model...")
    model, loss_history = train_model(
        data=data,
        hidden_channels=args.hidden_channels,
        out_channels=args.latent_channels,
        heads=args.heads,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        verbose_every=args.verbose_every,
    )

    print("Calculating attention-based prioritization scores...")
    node_results, edge_results = calculate_attention_scores(
        model=model,
        data=data,
        df_nodes=df_nodes,
        index_to_gene=index_to_gene,
    )

    node_output = (
        args.output_dir
        / "GAT_Results_Table.csv"
    )
    edge_output = (
        args.output_dir
        / "GAT_Network_Edges.csv"
    )
    loss_output = (
        args.output_dir
        / "Training_Loss.csv"
    )

    node_results.to_csv(
        node_output,
        index=False,
    )
    edge_results.to_csv(
        edge_output,
        index=False,
    )
    loss_history.to_csv(
        loss_output,
        index=False,
    )

    print("Analysis completed successfully.")
    print(f"Node results saved to: {node_output.resolve()}")
    print(f"Edge results saved to: {edge_output.resolve()}")
    print(f"Training loss saved to: {loss_output.resolve()}")


if __name__ == "__main__":
    main()

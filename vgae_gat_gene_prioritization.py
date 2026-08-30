import os
import random

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, VGAE


# ============================================================
# 1. Basic settings
# ============================================================

NODE_FILE = "node_features.xlsx"
EDGE_FILE = "ppi_edges.xlsx"

# Column names in node_features.xlsx
COL_GENE = "gene_symbol"
COL_LOGFC = "logFC"

# IMPORTANT:
# This column MUST contain adjusted P values, not raw P values.
COL_PADJ = "pvalue"

# This column should already contain normalized expression abundance.
COL_EXPR = "expression"

# Column names in ppi_edges.xlsx
COL_SOURCE = "source"
COL_TARGET = "target"

# VGAE-GAT parameters described in the Methods
HIDDEN_CHANNELS = 16
OUT_CHANNELS = 8
HEADS = 2
DROPOUT = 0.2
LEARNING_RATE = 0.01
EPOCHS = 200

# Random seed for reproducibility
SEED = 42


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# 3. Load and preprocess node features
# ============================================================

def load_node_data():
    if not os.path.exists(NODE_FILE):
        raise FileNotFoundError(
            f"Cannot find {NODE_FILE}"
        )

    df_nodes = pd.read_excel(
        NODE_FILE,
        converters={COL_GENE: str}
    )

    required_cols = [
        COL_GENE,
        COL_LOGFC,
        COL_PADJ,
        COL_EXPR
    ]

    missing_cols = [
        col for col in required_cols
        if col not in df_nodes.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing columns in {NODE_FILE}: {missing_cols}"
        )

    # Clean gene symbols
    df_nodes[COL_GENE] = (
        df_nodes[COL_GENE]
        .astype(str)
        .str.strip()
    )

    # Gene symbols must be unique because each graph node
    # must correspond to one gene.
    duplicated_genes = df_nodes[
        df_nodes[COL_GENE].duplicated()
    ][COL_GENE].tolist()

    if duplicated_genes:
        raise ValueError(
            "Duplicated gene symbols were detected in node_features.xlsx. "
            f"Examples: {duplicated_genes[:10]}"
        )

    # Convert numerical columns
    for col in [COL_LOGFC, COL_PADJ, COL_EXPR]:
        df_nodes[col] = pd.to_numeric(
            df_nodes[col],
            errors="coerce"
        )

    # Check missing values
    if df_nodes[
        [COL_LOGFC, COL_PADJ, COL_EXPR]
    ].isna().any().any():
        raise ValueError(
            "Missing or non-numeric values were detected "
            "in logFC, pvalue, or expression."
        )

    # --------------------------------------------------------
    # Adjusted P-value preprocessing
    # Methods:
    # padj is constrained to at least 1 × 10^-300,
    # followed by -log10 transformation.
    # --------------------------------------------------------

    if (df_nodes[COL_PADJ] < 0).any():
        raise ValueError(
            "Adjusted P values cannot be negative."
        )

    if (df_nodes[COL_PADJ] > 1).any():
        raise ValueError(
            "Some values in the pvalue column are > 1. "
            "Please confirm that this column contains adjusted P values "
            "rather than -log10 transformed values."
        )

    padj_clipped = np.clip(
        df_nodes[COL_PADJ].values,
        1e-300,
        1.0
    )

    df_nodes["neg_log10_adjP"] = -np.log10(
        padj_clipped
    )

    # --------------------------------------------------------
    # Node feature construction
    #
    # Methods:
    # 1. signed log2FC
    # 2. -log10(adj P)
    # 3. normalized expression abundance
    #
    # Then z-score standardization across genes.
    # --------------------------------------------------------

    raw_features = df_nodes[
        [
            COL_LOGFC,
            "neg_log10_adjP",
            COL_EXPR
        ]
    ].values

    scaler = StandardScaler()

    node_features = scaler.fit_transform(
        raw_features
    )

    x = torch.tensor(
        node_features,
        dtype=torch.float
    )

    # --------------------------------------------------------
    # Biological significance score B_i
    #
    # B_i =
    # [MinMax(|log2FC_i|)
    # + MinMax(-log10(adjP_i))] / 2
    # --------------------------------------------------------

    abs_logfc = np.abs(
        df_nodes[COL_LOGFC].values
    ).reshape(-1, 1)

    neglog_p = df_nodes[
        "neg_log10_adjP"
    ].values.reshape(-1, 1)

    minmax_fc = MinMaxScaler().fit_transform(
        abs_logfc
    ).flatten()

    minmax_p = MinMaxScaler().fit_transform(
        neglog_p
    ).flatten()

    bio_score = (
        minmax_fc + minmax_p
    ) / 2.0

    df_nodes["MinMax_abs_logFC"] = minmax_fc
    df_nodes["MinMax_neg_log10_adjP"] = minmax_p
    df_nodes["Bio_Score"] = bio_score

    return df_nodes, x


# ============================================================
# 4. Construct the PPI graph
# ============================================================

def load_ppi_graph(df_nodes):
    if not os.path.exists(EDGE_FILE):
        raise FileNotFoundError(
            f"Cannot find {EDGE_FILE}"
        )

    df_edges = pd.read_excel(
        EDGE_FILE,
        converters={
            COL_SOURCE: str,
            COL_TARGET: str
        }
    )

    required_cols = [
        COL_SOURCE,
        COL_TARGET
    ]

    missing_cols = [
        col for col in required_cols
        if col not in df_edges.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing columns in {EDGE_FILE}: {missing_cols}"
        )

    df_edges[COL_SOURCE] = (
        df_edges[COL_SOURCE]
        .astype(str)
        .str.strip()
    )

    df_edges[COL_TARGET] = (
        df_edges[COL_TARGET]
        .astype(str)
        .str.strip()
    )

    valid_genes = set(
        df_nodes[COL_GENE]
    )

    # --------------------------------------------------------
    # Remove PPI edges containing genes absent from DEG list
    # --------------------------------------------------------

    df_edges = df_edges[
        df_edges[COL_SOURCE].isin(valid_genes)
        &
        df_edges[COL_TARGET].isin(valid_genes)
    ].copy()

    # Remove input self-interactions
    df_edges = df_edges[
        df_edges[COL_SOURCE]
        !=
        df_edges[COL_TARGET]
    ].copy()

    # --------------------------------------------------------
    # Convert to an undirected graph and merge duplicated edges.
    #
    # A-B and B-A are treated as the same biological PPI.
    # --------------------------------------------------------

    undirected_pairs = []

    for source, target in zip(
        df_edges[COL_SOURCE],
        df_edges[COL_TARGET]
    ):
        gene1, gene2 = sorted(
            [source, target]
        )

        undirected_pairs.append(
            (gene1, gene2)
        )

    df_undirected = pd.DataFrame(
        undirected_pairs,
        columns=["gene1", "gene2"]
    )

    df_undirected = (
        df_undirected
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Each undirected interaction is represented by
    # two reciprocal directed edges:
    #
    # A -> B
    # B -> A
    # --------------------------------------------------------

    forward_edges = pd.DataFrame({
        COL_SOURCE: df_undirected["gene1"],
        COL_TARGET: df_undirected["gene2"]
    })

    reverse_edges = pd.DataFrame({
        COL_SOURCE: df_undirected["gene2"],
        COL_TARGET: df_undirected["gene1"]
    })

    df_directed = pd.concat(
        [forward_edges, reverse_edges],
        ignore_index=True
    )

    gene_to_index = {
        gene: idx
        for idx, gene
        in enumerate(df_nodes[COL_GENE])
    }

    index_to_gene = {
        idx: gene
        for gene, idx
        in gene_to_index.items()
    }

    edge_source = [
        gene_to_index[g]
        for g in df_directed[COL_SOURCE]
    ]

    edge_target = [
        gene_to_index[g]
        for g in df_directed[COL_TARGET]
    ]

    edge_index = torch.tensor(
        [edge_source, edge_target],
        dtype=torch.long
    )

    print(
        f"Number of genes: {len(df_nodes)}"
    )

    print(
        "Number of unique undirected PPI edges:",
        len(df_undirected)
    )

    print(
        "Number of directed message-passing edges:",
        edge_index.shape[1]
    )

    return (
        edge_index,
        gene_to_index,
        index_to_gene
    )


# ============================================================
# 5. Define the VGAE-GAT encoder
# ============================================================

class GATEncoder(torch.nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):
        super().__init__()

        # First multi-head GAT layer:
        # 2 heads × 16 channels = 32-dimensional hidden layer
        self.conv1 = GATConv(
            in_channels,
            HIDDEN_CHANNELS,
            heads=HEADS,
            concat=True,
            dropout=DROPOUT
        )

        # Latent mean
        self.conv_mu = GATConv(
            HIDDEN_CHANNELS * HEADS,
            out_channels,
            heads=1,
            concat=False,
            dropout=DROPOUT
        )

        # Latent log-standard deviation
        self.conv_logstd = GATConv(
            HIDDEN_CHANNELS * HEADS,
            out_channels,
            heads=1,
            concat=False,
            dropout=DROPOUT
        )

    def forward(
        self,
        x,
        edge_index
    ):
        x = self.conv1(
            x,
            edge_index
        )

        x = torch.relu(x)

        mu = self.conv_mu(
            x,
            edge_index
        )

        logstd = self.conv_logstd(
            x,
            edge_index
        )

        return mu, logstd


# ============================================================
# 6. Train VGAE-GAT
# ============================================================

def train_model(data):

    model = VGAE(
        GATEncoder(
            data.num_features,
            OUT_CHANNELS
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    training_history = []

    model.train()

    for epoch in range(
        1,
        EPOCHS + 1
    ):
        optimizer.zero_grad()

        z = model.encode(
            data.x,
            data.edge_index
        )

        # Graph reconstruction loss
        recon_loss = model.recon_loss(
            z,
            data.edge_index
        )

        # KL divergence loss divided by number of nodes
        kl_loss = (
            1.0 / data.num_nodes
        ) * model.kl_loss()

        total_loss = (
            recon_loss + kl_loss
        )

        total_loss.backward()
        optimizer.step()

        training_history.append({
            "Epoch": epoch,
            "Reconstruction_Loss":
                float(recon_loss.detach()),
            "KL_Loss":
                float(kl_loss.detach()),
            "Total_Loss":
                float(total_loss.detach())
        })

        if (
            epoch == 1
            or epoch % 20 == 0
            or epoch == EPOCHS
        ):
            print(
                f"Epoch {epoch:3d} | "
                f"Loss = {total_loss.item():.6f}"
            )

    pd.DataFrame(
        training_history
    ).to_csv(
        "GAT_Training_Loss.csv",
        index=False
    )

    return model


# ============================================================
# 7. Attention-based gene scoring
# ============================================================

def calculate_gene_scores(
    model,
    data,
    df_nodes,
    index_to_gene
):

    model.eval()

    with torch.no_grad():

        # ----------------------------------------------------
        # Extract attention coefficients from the FIRST
        # GAT layer.
        #
        # GATConv automatically adds self-loops.
        # ----------------------------------------------------

        _, (
            edge_index_with_loops,
            alpha
        ) = model.encoder.conv1(
            data.x,
            data.edge_index,
            return_attention_weights=True
        )

        # Average attention across the two heads
        alpha_mean = alpha.mean(
            dim=1
        )

    # --------------------------------------------------------
    # Remove self-loop attention coefficients BEFORE scoring
    # --------------------------------------------------------

    non_self_mask = (
        edge_index_with_loops[0]
        !=
        edge_index_with_loops[1]
    )

    source_nodes = (
        edge_index_with_loops[0][
            non_self_mask
        ]
    )

    target_nodes = (
        edge_index_with_loops[1][
            non_self_mask
        ]
    )

    attention_weights = (
        alpha_mean[
            non_self_mask
        ]
    )

    # Biological significance scores B_j
    bio_scores = torch.tensor(
        df_nodes["Bio_Score"].values,
        dtype=torch.float
    )

    # --------------------------------------------------------
    # Edge contribution:
    #
    # C_(i -> j) =
    # alpha_(i -> j) × B_j
    #
    # IMPORTANT:
    # B_j is the biological significance score
    # of the TARGET gene.
    # --------------------------------------------------------

    target_bio_scores = (
        bio_scores[target_nodes]
    )

    edge_contributions = (
        attention_weights
        *
        target_bio_scores
    )

    # --------------------------------------------------------
    # Final GAT-derived prioritization score:
    #
    # S_i =
    # sum over all outgoing edges
    # alpha_(i -> j) × B_j
    #
    # Therefore contributions are accumulated
    # according to SOURCE node i.
    # --------------------------------------------------------

    node_scores = torch.zeros(
        data.num_nodes,
        dtype=torch.float
    )

    node_scores.index_add_(
        0,
        source_nodes,
        edge_contributions
    )

    # Number of scored outgoing edges
    outgoing_edge_counts = torch.zeros(
        data.num_nodes,
        dtype=torch.long
    )

    outgoing_edge_counts.index_add_(
        0,
        source_nodes,
        torch.ones_like(
            source_nodes,
            dtype=torch.long
        )
    )

    # --------------------------------------------------------
    # Save edge-level information
    # --------------------------------------------------------

    edge_results = pd.DataFrame({
        "source": [
            index_to_gene[i.item()]
            for i in source_nodes
        ],
        "target": [
            index_to_gene[i.item()]
            for i in target_nodes
        ],
        "attention_weight":
            attention_weights.numpy(),
        "target_bio_score":
            target_bio_scores.numpy(),
        "edge_contribution":
            edge_contributions.numpy()
    })

    edge_results.to_csv(
        "GAT_Network_Edges.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save gene-level ranking
    # --------------------------------------------------------

    results = df_nodes.copy()

    results["GAT_Score"] = (
        node_scores.numpy()
    )

    results[
        "Scored_Outgoing_Edges"
    ] = outgoing_edge_counts.numpy()

    results = results.sort_values(
        by="GAT_Score",
        ascending=False
    ).reset_index(drop=True)

    results["Rank"] = (
        np.arange(
            1,
            len(results) + 1
        )
    )

    # Put the most important output columns first
    first_columns = [
        "Rank",
        COL_GENE,
        "GAT_Score",
        "Bio_Score",
        COL_LOGFC,
        COL_PADJ,
        "neg_log10_adjP",
        COL_EXPR,
        "Scored_Outgoing_Edges"
    ]

    remaining_columns = [
        col
        for col in results.columns
        if col not in first_columns
    ]

    results = results[
        first_columns
        +
        remaining_columns
    ]

    results.to_csv(
        "GAT_Results_Table.csv",
        index=False
    )

    print("\nTop 20 ranked genes:")
    print(
        results[
            [
                "Rank",
                COL_GENE,
                "GAT_Score",
                "Bio_Score"
            ]
        ].head(20)
    )

    return results


# ============================================================
# 8. Main program
# ============================================================

def main():

    set_seed(SEED)

    print(
        "Loading node features..."
    )

    df_nodes, x = load_node_data()

    print(
        "Constructing PPI network..."
    )

    (
        edge_index,
        gene_to_index,
        index_to_gene
    ) = load_ppi_graph(
        df_nodes
    )

    data = Data(
        x=x,
        edge_index=edge_index
    )

    print(
        "Training VGAE-GAT..."
    )

    model = train_model(
        data
    )

    print(
        "Calculating attention-based "
        "gene prioritization scores..."
    )

    calculate_gene_scores(
        model,
        data,
        df_nodes,
        index_to_gene
    )

    print(
        "\nAnalysis completed successfully."
    )

    print(
        "Generated files:"
    )

    print(
        "1. GAT_Results_Table.csv"
    )

    print(
        "2. GAT_Network_Edges.csv"
    )

    print(
        "3. GAT_Training_Loss.csv"
    )


if __name__ == "__main__":
    main()

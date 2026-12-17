# Graph attention-based gene prioritization

This repository contains the Python implementation of a variational graph autoencoder with a graph attention network encoder (VGAE-GAT) for prioritizing differentially expressed genes (DEGs) within a STRING-derived protein–protein interaction (PPI) network.

## 1. Node feature construction

For each gene, the node feature vector consists of three components:

$$
\mathbf{x}_i =
\left[
\log_2 FC_i,\,
-\log_{10}(P_{\mathrm{adj},i}),\,
E_i
\right]
$$

where $E_i$ denotes normalized gene expression abundance. Adjusted P values are clipped to a minimum of $10^{-300}$ before logarithmic transformation. All node features are standardized using z-score normalization.

## 2. Biological significance score

The biological significance score of gene $i$ is defined as:

$$
B_i =
\frac{
\operatorname{MinMax}(|\log_2 FC_i|)
+
\operatorname{MinMax}(-\log_{10}P_{\mathrm{adj},i})
}{2}
$$

## 3. PPI graph construction

Interactions involving genes absent from the DEG list are removed. Duplicated interactions and input self-loops are excluded. Each undirected interaction is represented by two reciprocal directed edges for bidirectional message passing.

## 4. VGAE-GAT model

The encoder consists of a multi-head GAT layer followed by two parallel single-head GAT layers that estimate the latent mean and log-standard deviation.

An inner-product decoder is used to reconstruct the PPI network.

The training objective is defined as:

$$
\mathcal{L}_{\mathrm{total}}
=
\mathcal{L}_{\mathrm{recon}}
+
\frac{1}{N}\mathcal{L}_{\mathrm{KL}}
$$

where $N$ denotes the number of nodes in the graph and $\mathcal{L}_{\mathrm{KL}}$ is the KL loss returned by the PyTorch Geometric VGAE implementation.

### Model configuration

| Parameter | Value |
|---|---:|
| Input feature dimension | 3 |
| Attention heads | 2 |
| Hidden channels per head | 16 |
| Concatenated hidden dimension | 32 |
| Latent dimension | 8 |
| Attention dropout | 0.2 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Training epochs | 200 |
| Random seed | 42 |

## 5. Attention-based gene prioritization

Attention coefficients are extracted from the first GAT layer and averaged across attention heads:

$$
\bar{\alpha}_{i\rightarrow j}
=
\frac{1}{H}
\sum_{h=1}^{H}
\alpha_{i\rightarrow j}^{(h)}
$$

where $H$ denotes the number of attention heads.

After excluding self-loops, the contribution of each directed edge is calculated as:

$$
C_{i\rightarrow j}
=
\bar{\alpha}_{i\rightarrow j}B_j
$$

The final gene prioritization score is calculated by summing the contributions of all outgoing edges:

$$
S_i =
\sum_{j\in\mathcal{N}(i),\,j\ne i}
\bar{\alpha}_{i\rightarrow j}B_j
$$

Genes are ranked in descending order according to $S_i$.

## 6. Input files

- `node_features.xlsx`: gene symbols, log2 fold changes, adjusted P values, and normalized expression abundance.
- `ppi_edges.xlsx`: source and target genes of PPI interactions.

## 7. Running the analysis

```bash
python vgae_gat_gene_prioritization.py
```

## 8. Output files

- `GAT_Results_Table.csv`: gene prioritization scores and rankings.
- `GAT_Network_Edges.csv`: edge-level attention weights and contributions.
- `GAT_Training_Loss.csv`: model training history.

## 9. License

See the LICENSE file for details.

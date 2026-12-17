# Graph attention-based gene prioritization

This repository contains the Python implementation of a variational graph autoencoder with a graph attention network encoder (VGAE-GAT) for prioritizing differentially expressed genes (DEGs) within a STRING-derived protein–protein interaction (PPI) network.

## 1. Node feature construction

For each gene, the node feature vector consists of three components:

```
x_i = [log2(FC_i), -log10(P_adj,i), E_i]
```

where E_i denotes normalized gene expression abundance. Adjusted P values are clipped to a minimum of 1e-300 before logarithmic transformation. All node features are standardized using z-score normalization.

## 2. Biological significance score

The biological significance score of gene i is defined as:

```
B_i = [MinMax(|log2(FC_i)|) + MinMax(-log10(P_adj,i))] / 2
```

where MinMax represents min–max normalization across all genes. This score integrates the magnitude and statistical significance of differential expression.

## 3. PPI graph construction

Interactions involving genes absent from the DEG list are removed. Duplicated interactions and input self-loops are excluded. Each undirected interaction is represented by two reciprocal directed edges for bidirectional message passing.

## 4. VGAE-GAT model

The encoder consists of a multi-head GAT layer followed by two parallel single-head GAT layers that estimate the latent mean and log-standard deviation.

An inner-product decoder is used to reconstruct the PPI network.

The training objective is defined as:

```
L_total = L_recon + (1/N) * L_KL
```

where:

- L_total: total training loss.
- L_recon: graph reconstruction loss.
- L_KL: KL divergence loss returned by the PyTorch Geometric VGAE implementation.
- N: number of nodes in the graph.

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

```
alpha_mean(i,j) = (1/H) * SUM[alpha_h(i,j), h = 1,...,H]
```

where:

- alpha_h(i,j): attention coefficient of the directed edge from gene i to gene j in attention head h.
- H: number of attention heads.
- alpha_mean(i,j): attention coefficient averaged across all attention heads.

After excluding self-loops, the contribution of each directed edge is calculated as:

```
C(i,j) = alpha_mean(i,j) * B_j
```

where B_j represents the biological significance score of the target gene j.

The final gene prioritization score is calculated by summing the contributions of all outgoing edges:

```
S_i = SUM[alpha_mean(i,j) * B_j]
```

The summation is performed over all outgoing edges from gene i, excluding self-loops.

Genes are ranked in descending order according to S_i.

## 6. Input files

### node_features.xlsx

The node feature file should contain the following columns:

| Column name | Description |
|---|---|
| gene_symbol | Gene symbol |
| logFC | Log2 fold change |
| pvalue | Adjusted P value |
| expression | Normalized expression abundance |

Note that the pvalue column must contain adjusted P values rather than raw P values or logarithmically transformed values.

### ppi_edges.xlsx

The PPI interaction file should contain the following columns:

| Column name | Description |
|---|---|
| source | Source gene symbol |
| target | Target gene symbol |

## 7. Software dependencies

The graph-learning framework was implemented in Python using the following packages:

- NumPy
- pandas
- scikit-learn
- PyTorch
- PyTorch Geometric
- openpyxl

## 8. Running the analysis

Place the required input files in the same directory as the Python script.

Run the following command:

```bash
python vgae_gat_gene_prioritization.py
```

## 9. Output files

The analysis generates the following output files:

- GAT_Results_Table.csv: gene prioritization scores and rankings.
- GAT_Network_Edges.csv: edge-level attention weights and contributions.
- GAT_Training_Loss.csv: model training history.

## 10. Code availability

The source code used for graph attention-based gene prioritization in this study is provided in:

`vgae_gat_gene_prioritization.py`

## 11. License

This project is distributed under the Apache License 2.0. See the LICENSE file for details.

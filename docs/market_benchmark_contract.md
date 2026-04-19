# Market Benchmark Contract (v1.0)

This document defines the unified reporting schema for financial agent experiments, ensuring compatibility with the core Maze exploration analysis framework.

## Field Definitions

| Field | Maze Equivalent | Description | Unit / Calculation |
| :--- | :--- | :--- | :--- |
| **method** | algorithm_id | Name of the training architecture. | String |
| **seed** | env_seed | Random seed for reproducibility. | Integer |
| **generation** | generation | Current evolution generation. | Integer |
| **profit** | success_rate | Total net return at the end of episode/eval. | Decimal (1.0 = +100%) |
| **drawdown** | penalty_score | Maximum peak-to-trough decline. | Decimal (Absolute) |
| **sharpe_like** | stability | Average Return / Volatility (Risk-adjusted). | Decimal |
| **turnover** | activity_density | Frequency of position changes. | Count / Episode Length |
| **motif_count** | motif_count | Number of successful patterns stored in MotifBank. | Integer |
| **niche_count** | niche_count | Number of active behavioral niches in NicheArchive. | Integer |
| **score** | final_score | The primary optimization objective (fitness). | Decimal |

## Reporting Constraints

1.  **Format**: CSV or JSON.
2.  **Aggregation**: All metrics must be averaged over at least 5 evaluation seeds per reported row.
3.  **Baseline**: All reports must include a `q_learning` or `random` baseline for normalization.
4.  **State Space**: The size of the encoded state space must be recorded in the header metadata.

## Goal

Enable the AI research team to plot **"Exploration Efficiency vs. Financial Alpha"** across different domains using a single visualization pipeline.

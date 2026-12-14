# ddnests.jl

A Julia package for **Data-Driven Nests (DDnests)** demand estimation. It jointly estimates the nesting structure and structural parameters of nested logit models from market-level data, without requiring the researcher to pre-specify product groupings.

## Overview

Traditional nested logit models require the researcher to define product groups (nests) a priori. `ddnests.jl` treats the nesting structure as an unknown object to be estimated from the data. By default it follows the procedure of the paper step by step: a two-stage grouped fixed-effects classifier with price groups, the number of price groups G and of nests K chosen by cross-validation on products, and a second-step nested logit IV at K*.

The package implements the full estimation pipeline:

1. **Price stage** — log price on group-specific slopes on (X, Z) and price-group × market intercepts, G price groups; its fitted values are p̂
2. **Demand stage** — y = log s_j − log s_0 on nest-specific slopes on (p̂, X) and nest × market intercepts, K nests
3. **G and K selection** — 10-fold cross-validation on products: elbow (chord and percentage drop) of the held-out MSE; for K, candidates whose full-sample IV σ falls outside (0, 1) are dropped
4. **Structural Estimation** — Second-step OLS and IV (2SLS) estimation of the nested logit at K*
5. **Elasticity Computation** — Own-price, within-nest cross-price, and across-nest cross-price elasticities (Nevo 2001 convention; pooled statistics also returned)
6. **Visualization** — Elbow plots and elasticity heatmaps

The earlier reduced-form classifier (one linear first stage for price, then an EM classification) remains available with `method = :kmeans`.

Instrument construction utilities (`gandhi_houde_iv`, `hausman_iv`) are provided as helpers; users build their instrument matrix externally and pass it directly to the package.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/m-almagro/ddnests")
```

Or in development mode:

```julia
] dev path/to/ddnests
```

## Quick Start

```julia
using ddnests, DataFrames, CSV

# Load your panel data (one row per product-market observation)
df = DataFrame(CSV.File("your_data.csv"))

# Step 1: Build instruments externally (user's choice of strategy).
# The paper: Gandhi-Houde instruments over the products of competing brands.
Z_mat = gandhi_houde_iv(df, [:log_size, :log_qty], :market_id, :product_id; brand_col=:brand)
# Add instrument columns to DataFrame
df.gh_iv1 = Z_mat[:, 1]
df.gh_iv2 = Z_mat[:, 2]

# Step 2: Run the full DDNL pipeline
result = ddnl_from_df(df;
    y_col          = :log_share_ratio,    # log(s_j / s_0)
    price_col      = :log_price,          # log prices
    product_col    = :product_id,         # product identifier
    market_col     = :market_id,          # market identifier
    share_col      = :market_share,       # market shares
    x_cols         = [:log_size, :log_qty], # exogenous characteristics
    Z_cols         = [:gh_iv1, :gh_iv2],  # instrument columns
    # Paper procedure by default: G and K by 10-fold cross-validation on products
    # (expensive). Fix them to skip the cross-validation, e.g. G = 4, K = 4.
    verbose        = true
)

# Access results
println("Optimal K: ", result.optimal_k)
println("Nesting parameters: ", result.estimation.sigma)
println("Group assignments: ", result.group_labels)

# Generate plots
plot_elbow(result.elbow; style=:combined, save_path="elbow.pdf")
plot_elasticity_heatmap(result.elasticity_matrix,
    result.classifications[findfirst(c -> c.k == result.optimal_k, result.classifications)].groups;
    save_path="elasticity_heatmap.png")
```

## Choice of G and K

### Cross-validation on products (`:out_of_sample_elbow`, default — the paper)

Products are split into 10 folds (`cv_folds`, the paper's seed 20261110). For each
fold, the stage is estimated on the training products only (no warm start from the
full sample); each held-out product goes to the group whose fitted line gives the
smallest sum of squared residuals over its markets, and is scored with those
residuals. CV-MSE = mean over folds of held-out SSR / held-out observations.

- **G\*** (`cv_price`, `select_g`): the larger of the chord and percentage-drop
  elbows of CV-MSE(G), G = 2..8.
- **K\*** (`cv_demand`, `select_k_cv`), given G\*: candidates are the chord and
  percentage-drop elbows of CV-MSE(K), K = 2..8; a candidate is dropped if the
  full-sample second step at that K gives an IV σ outside (0, 1); K\* is the largest
  remaining candidate (the chord elbow if none remains).

The cross-validation is expensive (the paper's took about 3 hours on 160 cores);
`only_folds` in `cv_price` and `cv_demand` runs a subset of the folds, e.g. one per
cluster job.

```julia
result = ddnl(data)                 # G and K by cross-validation
result = ddnl(data; G=4, K=4)       # fixed G and K
```

### In-sample elbow (`:in_sample_elbow`)

The same rule (two elbows, σ check, largest candidate) on the full-sample SSR over
`K_range`. Faster; the number of price groups `G` must be given.

```julia
result = ddnl(data; G=4, k_selection=:in_sample_elbow)
```

## Validation against the paper

`examples/validate_pricegroups.jl` runs the paper's baseline procedure on the beer
data and compares each step with the files of the replication pipeline
(`DDNL_DATA_DIR` = the `data_replication` folder):

| Step | Package vs pipeline |
|---|---|
| Price stage, G = 4 | identical price groups; SSR 1795.7314; p̂ equal to 4e-15 |
| Demand stage, K = 2..10 | identical nests for every K; identical SSR |
| G\* and K\* from the pipeline's fold results | G\* = 4; K elbows 4 (chord) and 3 (pct drop); K\* = 4 |
| Second step at K\* = 4 | IV log price −0.643 (0.046); σ = 0.614, 0.906, 0.423, 0.130 |
| Elasticities | own-price median −1.518, mean −2.240 (1.645); within-nest cross 0.004 (0.019) |
| Cross-validation, fold 1 (`VALIDATE_CV_FOLD=1`) | same folds; held-out MSE 0.03427082 (price, G = 4) and 3.72941242 (demand, K = 4) |

On 2026-12-14 all 30 checks passed (Julia 1.11.6, 7 threads; about 2 hours, most
of it the demand stage at K = 8..10).

## Missing Data Handling

The package handles unbalanced panels where some products are absent from certain markets:

- Observations with `Y = 0` are treated as missing (absent from that market).
- A **balance check** is run before classification, reporting coverage statistics and warnings.
- Missing observations are excluded from parameter estimation but the panel structure is preserved.
- If any product appears in fewer than 2 markets, a warning is issued (classification may be unreliable).

## Methodology

### The Nested Logit Model

The nested logit model partitions J products into K groups (nests). Consumer i's indirect utility for product j in market m is:

```
u_{ijm} = x_j' B + a p_{jm} + xi_{jm} + zeta_{igm} + (1 - sigma_g) eps_{ijm}
```

where sigma_g in (0,1) is the nesting parameter for group g.

The log market share ratio takes the linear form:

```
log(s_{jm}) - log(s_{0m}) = x_j' B + a p_{jm} + sigma_g log(s_{j|g,m}) + xi_{jm}
```

### Classification Algorithm (two-stage classifier with price groups)

Both stages solve the same grouped fixed-effects (GFE) least-squares problem on the
product-markets where the product is sold:

```
price stage : p_jm = γ_g(j)' w_jm + κ_g(j)m + ω_jm,     w = (X, Z)
demand stage: y_jm = β_k(j)' (p̂_jm, x_jm) + λ_k(j)m + v_jm
```

Given the groups, slopes and group × market intercepts are estimated by least
squares; given the parameters, each product moves to the group with the smallest
sum of squared residuals over its markets; the two steps alternate until the
assignment does not change. Each stage keeps the best of max(G(P+M)·50, 2000)
random starting partitions and 100 partitions from k-means on product-level
regression coefficients, run in parallel over threads. Price groups are ordered by
mean log price; nest labels can be renamed to match reference labels
(`align_labels`). The random seeds are those of the replication pipeline, so the
package finds the paper's partitions.

### Instrumental Variables

The user supplies their own instrument matrix Z for price endogeneity. Helper functions are provided:

**`gandhi_houde_iv`**: Mean squared deviation of product characteristics from the products of competing brands in the same market (`brand_col`; without it, from the other products).

**`hausman_iv`**: Leave-one-out mean price across other markets for the same product.

Group instruments for within-nest shares are built internally during estimation; the nest sums run over the products sold in each market.

## Data Requirements

Your input DataFrame must contain:

| Column | Description |
|--------|-------------|
| Product ID | Unique product identifier (integer or string) |
| Market ID | Unique market identifier (integer or string) |
| `y` | Dependent variable: `log(s_j / s_0)` where `s_0` is the outside option share |
| Price | (Log) prices |
| Market share | Product-level market shares `s_j` |
| Characteristics | At least one exogenous product characteristic |
| Instruments | Columns forming the price instrument matrix Z |

**Data structure:** The data should be a balanced or unbalanced panel with one row per product-market observation. Products not present in a market should have `y = 0` (the package treats zeros as missing).

## API Reference

### Types

#### `DDNLData`
Input data container.
- `Y::Vector{Float64}` — Dependent variable log(s_j/s_0)
- `X::Matrix{Float64}` — Exogenous characteristics (JM x P)
- `prices::Vector{Float64}` — Observed prices (JM x 1)
- `shares::Matrix{Float64}` — Market shares (J x M)
- `product_id::Vector{Int}` — Product identifiers
- `market_id::Vector{Int}` — Market identifiers
- `Z::Matrix{Float64}` — Instrument matrix for price endogeneity (user-supplied)
- `J::Int` — Number of products
- `M::Int` — Number of markets
- `P::Int` — Number of characteristics

#### `DDNLOptions`
Configuration for the estimation pipeline.
```julia
DDNLOptions(;
    method = :pricegroups,     # paper's two-stage classifier; :kmeans / :em = earlier reduced-form classifier
    G = 0,                     # price groups; 0 = choose by cross-validation over G_range
    G_range = 1:8,
    K = 0,                     # nests; 0 = choose by `k_selection`
    K_range = 1:10,            # K classified on the full sample
    K_cv_range = 1:8,          # K in the cross-validation
    k_selection = :out_of_sample_elbow,   # (paper) or :in_sample_elbow (needs G)
    cv_folds = 10, fold_seed = 20261110,  # the paper's product folds
    n_starts = 2000,           # floor of the random starts: max(G(P+M)·50, n_starts)
    n_kmeans = -1,             # k-means starts; -1 = 100 for :pricegroups, 0 for :kmeans
    pg_nsim = 0,               # TESTING ONLY: random starts instead of the rule
    tol = 1e-5, max_iter = 1000,          # EM (reduced-form classifier)
    intercept_type = :market,  # :market, :baseline, or :none (second step)
    group_dummies_utility = false,  # include K-1 group dummies in utility
    verbose = true
)
```

`DDNLResult` also holds `price_stage` (a `PriceStageResult`: price groups, slopes,
intercepts, p̂) and `cv` (fold tables, G selection, folds; `nothing` if G and K were
fixed).

### Functions

#### High-Level Pipeline

```julia
ddnl(data::DDNLData; folds=nothing, references=Dict(), kwargs...) -> DDNLResult
ddnl(data::DDNLData, opts::DDNLOptions; folds=nothing, references=Dict()) -> DDNLResult
ddnl_from_df(df::DataFrame; y_col, price_col, product_col, market_col,
             share_col, x_cols, Z_cols, folds, references, kwargs...) -> DDNLResult
```

#### Instrument Helpers

```julia
gandhi_houde_iv(df, characteristics, market_col, product_col; brand_col=nothing) -> Matrix{Float64}
hausman_iv(df, price_col, product_col, market_col) -> Vector{Float64}
```

Users call these to build their instrument matrix, then pass it via `Z_cols` (in `ddnl_from_df`) or directly as the `Z` field in `DDNLData`.

#### Classification (two-stage classifier with price groups)

```julia
price_stage(data, G, opts) -> PriceStageResult
demand_stage(data, price, K, opts; reference=nothing) -> ClassificationResult
classify_pricegroups(data, opts; G, K_range, references) -> (PriceStageResult, Vector{ClassificationResult})
align_labels(labels, reference, K) -> (labels_renamed, agreement)
cv_folds(J; n_folds=10, seed=20261110) -> Vector{Int}
cv_price(data, folds, G_range, opts; only_folds=nothing) -> (results, heldout_groups)
cv_demand(data, folds, G, heldout_groups, K_range, opts; only_folds=nothing) -> DataFrame
cv_curve(results, :G or :K) -> DataFrame
select_g(cv_price_results) -> (G_star, G_chord, G_pct, ...)
select_k_cv(cv_demand_results, data, classifications, opts) -> ElbowResult
select_k_rule(k_vals, curve, sigma_ok) -> ElbowResult
```

#### Classification (earlier reduced-form classifier)

```julia
classify(data::DDNLData, opts::DDNLOptions, K::Int) -> ClassificationResult
classify_all(data::DDNLData, opts::DDNLOptions) -> Vector{ClassificationResult}
```

#### Elbow Selection

```julia
find_elbow_chord(k_vals, ssr_vals) -> (k_star, distances)
find_elbow_secondderiv(k_vals, ssr_vals) -> (k_star, pct_drops, second_derivs)
select_k(classifications, data, opts) -> ElbowResult   # in-sample rule, reduced-form classifier
```

#### Second-Step Estimation

```julia
second_step_estimate(data, gi, K, opts) -> EstimationResult
ols_robust(Y, X) -> (beta, se)
iv_2sls(Y, X, Z) -> (beta, se)
```

#### Elasticities

```julia
elasticity_summary(shares, gi, beta_price, sigma, J, M) -> NamedTuple
compute_elasticities(shares, gi, beta_price, sigma, J, M) -> Matrix{Float64}
elasticity_stats(summary) -> DataFrame
aggregate_elasticities(summary) -> NamedTuple
block_elasticity_dataframe(summary) -> DataFrame
elasticity_dataframe(elas_mat) -> DataFrame
```

Elasticities are computed market by market from the nested-logit formulas. Following Nevo (2001), each product's own elasticity and each pair's cross elasticity are first averaged across the markets in which the product, or both products, are sold. The summary statistics are then taken across products (own: median, mean, SD) and across ordered pairs (cross within and across nests: mean, SD), without weights. The pooled product–market convention of Miller and Weinberg (2017) is also returned under `pooled_*` names; it weights each product by the number of markets in which it is sold. The SDs measure dispersion, not sampling uncertainty.

- **`elasticity_summary`**: runs the market-by-market computation once and returns the J × J matrix together with the product-level and pooled statistics and the K × K block matrix of mean cross elasticities by (nest of j, nest of i).
- **`compute_elasticities`**: the J × J matrix only; entry (j,i) is the unweighted mean over the markets in which both products are sold.
- **`elasticity_stats`**: per-nest statistics: number of products, own-price median, mean and SD across the nest's products, within-nest and across-nest mean cross elasticities over pairs, mean number of markets per product.
- **`aggregate_elasticities`**: overall statistics: own-price median, mean and SD across products; within- and across-nest cross means and SDs over pairs; the same under the pooled convention (`pooled_*`).
- **`block_elasticity_dataframe`**: the K × K block matrix as a DataFrame.
- **`elasticity_dataframe`**: converts the J × J matrix to a labeled DataFrame.

`ddnl()` stores the summary in `result.elasticity_summary`, the J × J matrix in `result.elasticity_matrix` and the per-nest table in `result.elasticity_stats`.

#### Balance Check

```julia
balance_check(data::DDNLData, opts::DDNLOptions) -> NamedTuple
```

Reports panel balance diagnostics: min/mean/max markets per product, and warns about missing data.

## Performance Tips

- **Use multiple threads.** Both stages run their starting partitions in parallel across threads. Start Julia with:
  ```bash
  julia --threads=auto
  ```

- **The cross-validation dominates the cost.** On the beer data (J = 2806, M = 48) the full-sample classifier (G = 4, K = 1..10) takes about 30 minutes on 16 cores and the cross-validation about 3 hours on 160 cores. Fix `G` and `K`, or run the folds as separate jobs with `only_folds`.

- **Use `K_range = 1:10` and `K_cv_range = 1:8`** (the paper's grids). Narrow ranges give the chord method too few points.

## Package Structure

```
ddnests/
├── Project.toml
├── README.md
├── src/
│   ├── ddnests.jl   # Main module, high-level API
│   ├── types.jl             # All type definitions
│   ├── utils.jl             # Weighted stats, dummies, sparse helpers
│   ├── instruments.jl       # GH and Hausman IV helpers
│   ├── pricegroups.jl       # Two-stage classifier with price groups, cross-validation for G and K
│   ├── classification.jl    # Earlier reduced-form classifier (EM)
│   ├── elbow.jl             # Distance-elbow methods
│   ├── estimation.jl        # Second-step OLS + IV estimation
│   ├── elasticities.jl      # Elasticity computation and statistics
│   └── plotting.jl          # Elbow plots and elasticity heatmaps
├── test/
└── examples/
    ├── quickstart.jl
    ├── monte_carlo_example.jl
    └── validate_pricegroups.jl   # The paper's baseline step by step vs the replication pipeline
```

## Citation

If you use this package in your research, please cite:

```
@article{ddnl2026,
  title={Data-Driven Nested Logit},
  author={...},
  year={2026}
}
```

## License

MIT

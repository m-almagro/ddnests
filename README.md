# ddnests.jl

A Julia package for **Data-Driven Nested Logit (DDNL)** demand estimation. It jointly estimates the nesting structure and structural parameters of nested logit models from market-level data, without requiring the researcher to pre-specify product groupings.

Developed by Milena Almagro and Juan Felipe Herrera. The method is from "Data-Driven Nests" by Milena Almagro, Kenneth H. Lai and Elena Manresa.

## Overview

Traditional nested logit models require the researcher to define product groups (nests) a priori. `ddnests.jl` treats the nesting structure as an unknown object to be estimated from the data. By default it follows the paper's procedure step by step: a two-stage grouped fixed-effects classifier with price groups, the number of price groups G and of nests K chosen by cross-validation on products, and a second-step nested logit IV at K*.

The package implements the full estimation pipeline:

1. **Instrument Construction** — Gandhi-Houde (GH, over competing brands) and Hausman instruments for price
2. **Price stage** — log price on group-specific slopes on (X, Z) and price-group × market intercepts, G price groups; its fitted values are p̂
3. **Demand stage** — y = log s_j − log s_0 on nest-specific slopes on (p̂, X) and nest × market intercepts, K nests
4. **G and K selection** — 10-fold cross-validation on products: elbow (chord and percentage drop) of the held-out MSE; for K, candidates whose full-sample IV σ falls outside (0, 1) are dropped
5. **Structural Estimation** — Second-step OLS and IV (2SLS) estimation of the nested logit at K*
6. **Elasticity Computation** — Own-price, within-nest cross-price, and across-nest cross-price elasticities (Nevo 2001 convention; pooled statistics also returned)
7. **Visualization** — Elbow plots and elasticity heatmaps

The earlier reduced-form classifier (one linear first stage for price, then the classification) remains available with `method = :kmeans`.

## Installation

The package is developed in its own repository,
[github.com/m-almagro/ddnests](https://github.com/m-almagro/ddnests). Pin a commit
for reproducible results:

```julia
using Pkg
Pkg.add(url="https://github.com/m-almagro/ddnests", rev="<commit>")
```

The replication repository (`m-almagro/DataDrivenNests_Replication`) carries a
generated copy of the same code in `Package/DataDrivenNests` (module name
`DataDrivenNests`; see `MIRROR.md` there). From a clone of that repository:

```julia
Pkg.develop(path="Package/DataDrivenNests")
```

## Tests

From the package folder:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

The suite (utilities, instruments, classification, elbow selection, estimation,
elasticities, full pipeline on simulated data) runs in about a minute, including the two-stage classifier with price groups
(`test_pricegroups.jl`); on 2026-12-14 all tests passed (Julia 1.11.6).

## Validation against the replication pipeline

**Paper baseline (price groups).** `examples/validate_pricegroups.jl` runs the
paper's procedure with the package on the beer data and compares each step with
the pipeline's files (`code/julia/2b_classifier_pricegroups.jl`,
`2a_cv_pricegroups.jl`, `3a_second_step.jl` and `functions_pricegroups.jl`):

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

The nest labels are renamed to the pipeline's reference,
`crosswalks/nest_label_reference.csv` of the replication repository (used by
`2b_classifier_pricegroups.jl` since 2026-12-13). Outside that repository, set
`DDNL_LABEL_REF` to the file or `DDNL_REPLICATION_DIR` to the repository. Renaming
does not change any partition. The reference equals the paper's
`classification_results_pricegroups.csv` for every K (checked on 2026-12-16), so
step 2 compares the same labels as the 2026-12-14 run, which renamed to the
earlier reference `classification_results.csv`.

**Earlier reduced-form classifier.** `examples/legacy_reduced_form/` keeps the
checks of the reduced-form classifier (`method = :kmeans`) against the earlier
versions of the paper. Given the same nests, the package reproduces that second
step exactly: with the K = 4 classification of `classification_results.csv`,
`second_step_estimate` and `elasticity_summary` give every coefficient, HC1
standard error and elasticity row of `output/tables/estimation_results_k4.tex`
to the three printed decimals (IV: log price −0.416 (0.039), σ = 0.523, 0.807,
0.336, 0.042).

`examples/beer_market_example.jl` runs the paper's baseline from the data
(set `DDNL_DATA_DIR` to the `data_replication` folder): G and K by
cross-validation, the paper's number of starts, second step at K\*. It writes
only files prefixed `package_`. `DDNL_G=4 DDNL_K=4` fixes the paper's G\* and
K\* and skips the cross-validation.

## Quick Start

```julia
using ddnests, DataFrames

# Load your panel data (one row per product-market observation)
df = DataFrame(CSV.File("your_data.csv"))

# Run the full DDNL pipeline
result = ddnl_from_df(df;
    y_col          = :log_share_ratio,    # log(s_j / s_0)
    price_col      = :log_price,          # log prices
    product_col    = :product_id,         # product identifier
    market_col     = :market_id,          # market identifier
    share_col      = :market_share,       # market shares
    x_cols         = [:log_size, :log_qty], # exogenous characteristics
    # price instruments built by the package: Gandhi-Houde over competing brands
    iv_characteristics = [:log_size, :log_qty],
    brand_col      = :brand,
    iv_type        = :GH,                 # or :hausman
    # ...or any instrument you built yourself, as columns of df:  Z_cols = [:z1, :z2]
    # Paper procedure by default: G and K by 10-fold cross-validation (expensive).
    # Fix them to skip the cross-validation, e.g. G = 4, K = 4.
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

## Missing Data Handling

The package handles unbalanced panels where some products are absent from certain markets:

- Observations with `Y = 0` are treated as missing (absent from that market), as in the replication pipeline. `ddnl_from_df` identifies sold products by a positive share and stops if a sold row has `y = 0` exactly.
- A **balance check** is run before classification, reporting coverage statistics and warnings.
- Missing observations are excluded from parameter estimation but the panel structure is preserved.
- If any product appears in fewer than 2 markets, a warning is issued (classification may be unreliable).

## Methodology

### The Nested Logit Model

The nested logit partitions the J products into K nests. In the notation of the
paper, the utility of consumer i for product j in nest k(j) and market m is

```
u_{ijm} = δ_{jm} + ζ_{i,k(j),m} + σ_{k(j)} ε_{ijm},    δ_{jm} = β_p p_{jm} + x_{jm}' β_x + ξ_{jm}
```

with σ_k ∈ (0, 1] the nest parameter. σ_k = 1 is the plain logit; a smaller σ_k
means more correlated preferences within nest k (closer substitutes). p_{jm} is
the log price, so β_p is the price elasticity scale. Market shares satisfy
(Berry, 1994)

```
log(s_{jm}) − log(s_{0m}) = β_p p_{jm} + x_{jm}' β_x + (1 − σ_{k(j)}) log(s_{j|k(j),m}) + ξ_{jm}
```

where `s_{j|k,m}` is the share of product j within its nest. The second step
estimates this equation by 2SLS with market fixed effects; the coefficient on
log(s_{j|k,m}) is 1 − σ_k and the package reports σ_k (and its standard error).
Models with σ_k outside (0, 1) are inconsistent with utility maximization.

### Classification Algorithm (two-stage classifier with price groups)

Section 4.1 of the paper. Both stages solve the same grouped fixed-effects (GFE)
least-squares problem on the product-markets where the product is sold:

```
price stage : p_jm = γ_g(j)' w_jm + κ_g(j)m + ω_jm,     w = (X, Z)    
demand stage: y_jm = β_k(j)' (p̂_jm, x_jm) + λ_k(j)m + v_jm
```

Given the groups, slopes and group × market intercepts are estimated by least
squares (`pg_fit`); given the parameters, each product moves to the group with the
smallest sum of squared residuals over its markets (`pg_costs`). The two steps
alternate until the assignment does not change. Each stage keeps the best of
max(G(P+M)·50, 2000) random starting partitions and 100 partitions from k-means on
product-level regression coefficients (Section 4.3.2), run in parallel over
threads. Price groups are ordered by mean log price; nest labels can be renamed to
match reference labels (`align_labels`). The random seeds are the pipeline's, so
the package finds the same partitions.

### Choice of G and K (cross-validation on products)

Products are split into 10 folds (`cv_folds`, the paper's seed). For each fold,
the stage is estimated on the training products; each held-out product goes to
the group whose fitted line gives the smallest sum of squared residuals over its
markets, and is scored with those residuals. CV-MSE = mean over folds of held-out
SSR / held-out observations.

- **G\*** (`cv_price`, `select_g`): the larger of two elbows of CV-MSE(G), G = 2..8.
- **K\*** (`cv_demand`, `select_k_cv`), given G\*: candidates are the two elbows
  of CV-MSE(K), K = 2..8; a candidate is dropped if the full-sample second step at
  that K gives an IV σ outside (0, 1); K\* is the largest remaining candidate, or
  the chord elbow if none remains.

The two elbows (Section 4.3.1 of the paper): (1) **chord** — normalize the (K, MSE)
plane to [0,1]², take the K with the largest distance to the chord between
(2, MSE(2)) and (K̄, MSE(K̄)); (2) **percentage drop** — with
d(K) = [MSE(K−1) − MSE(K)]/MSE(K−1), the K that maximizes d(K) − d(K+1)
(`find_elbow_secondderiv`; the field `ElbowResult.k_secondderiv`).
`k_selection = :in_sample_elbow` applies the same rule to the full-sample SSR instead.

### Instrumental Variables

Two IV strategies are available for addressing price endogeneity:

**Gandhi-Houde (GH) instruments** — For each product j of brand b(j) in market m and characteristic x:

```
GH_{j,x,m} = (1/(J_m - J_{b(j),m})) Σ_{k∈m, b(k)≠b(j)} (x_j - x_k)²
```

where J_m and J_{b(j),m} count the products (of brand b(j)) sold in market m. The instrument is 0 if no other brand is sold in m. This captures product differentiation from competing brands in the same market. Pass the brand column with `brand_col`. Without it, each product is its own brand, so the average runs over the other products in the market: GH_{j,x,m} = (1/(J_m - 1)) Σ_{k∈m, k≠j} (x_j - x_k)².

**Hausman instruments** — Leave-one-out mean price across other markets:

```
Hausman_{j,m} = [Σ_{m'≠m} price_{j,m'}] / (N_j - 1)
```

For the endogenous within-nest shares `log(s_{j|g})`, the package constructs instruments from exogenous characteristics:

```
IV_{jm,p,k} = log(exp(x_{jm,p}) / Σ_{i∈k, sold in m} exp(x_{im,p}))
```

The sum runs only over the products of nest `k` sold in market `m`. With market fixed effects, the market-dummy columns give `-log J_km`, where `J_km` is the number of products of nest `k` sold in market `m`.

The second step is 2SLS with both sets of instruments (price and within-nest shares); OLS is reported alongside.

### Elasticity Formulas

The nested logit elasticities are:

**Own-price:**
```
ε_{jj} = (β_p / σ_g) × [1 - σ_g × s_j - (1 - σ_g) × s_{j|g}]
```

**Cross-price (same nest):**
```
ε_{ji} = β_p × [(1 - 1/σ_g) × s_{i|g} - s_i]
```

**Cross-price (different nest):**
```
ε_{ji} = -β_p × s_i
```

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

**Data structure:** `ddnl_from_df` takes one row per product-market: either the balanced J·M panel (unsold products with share 0) or only the rows of products sold in each market. A product is sold in a market when its share is positive, as in the replication pipeline; unsold cells are filled in, and instruments built by the package use only sold products. Internally the package works on the balanced J·M panel sorted by product, then market, and marks unsold cells by `y = 0`, the pipeline's convention. A sold row with `y` exactly 0 would therefore be dropped, so `ddnl_from_df` stops with an error if it finds one. `check_layout` verifies a `DDNLData` built by hand.

## API Reference

### Types

#### `DDNLData`
Input data container.
- `Y::Vector{Float64}` — Dependent variable log(s_j/s_0)
- `X::Matrix{Float64}` — Exogenous characteristics (JM × P)
- `prices::Vector{Float64}` — Observed prices (JM × 1)
- `shares::Matrix{Float64}` — Market shares (J × M)
- `product_id::Vector{Int}` — Product identifiers
- `market_id::Vector{Int}` — Market identifiers
- `Z::Matrix{Float64}` — Excluded price instruments (any: GH, Hausman, cost or shift-share instruments). The within-nest share instruments are built by the package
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
    k_selection = :out_of_sample_elbow,   # paper (CV); :in_sample_elbow = full-sample SSR (needs G)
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

#### `PriceStageResult`
Price stage (`method = :pricegroups`).
- `G::Int`, `groups::Vector{Int}` — Number of price groups and price group of each product
- `gamma::Matrix{Float64}` (G × P), `kappa::Matrix{Float64}` (G × M) — Slopes and price-group × market intercepts
- `ssr::Float64`, `r2::Float64` — SSR of log price and R² of log price on p̂
- `p_hat::Vector{Float64}` — Fitted log price (J·M; NaN where the product is not sold)

#### `ClassificationResult`
Output from classification for a single K.
- `k::Int` — Number of groups
- `groups::Matrix{Int}` — Group indicator matrix (J × K)
- `group_labels::Vector{Int}` — Group assignment vector (1…K)
- `parameters::Vector{Float64}` — Nest-specific slopes of the classifier
- `ssr::Float64` — Sum of squared residuals
- `converged::Bool` — Whether the assignment iterations converged

#### `ElbowResult`
Output from K selection.
- `k_chord::Int` — Optimal K via chord method
- `k_secondderiv::Int` — Optimal K via second-derivative method
- `k_star::Int` — Recommended K (validated)
- `ssr_by_k::Vector{Float64}` — SSR values for each K
- `distances::Vector{Float64}` — Perpendicular distances (chord method)

#### `EstimationResult`
Output from second-step estimation.
- `k::Int` — Number of groups
- `beta_OLS::Vector{Float64}` — OLS coefficients
- `se_OLS::Vector{Float64}` — OLS robust standard errors
- `beta_IV::Vector{Float64}` — IV coefficients
- `se_IV::Vector{Float64}` — IV robust standard errors
- `sigma::Vector{Float64}` — Nesting parameters (σ_k, one per group)
- `sigma_se::Vector{Float64}` — Standard errors of nesting parameters
- `coef_names::Vector{String}` — Coefficient names
- `iv_spec::Symbol` — IV specification used (:price, :group, or :full)

#### `DDNLResult`
Complete pipeline output.
- `data::DDNLData` — Input data
- `options::DDNLOptions` — Configuration used
- `classifications::Vector{ClassificationResult}` — Results for each K
- `elbow::ElbowResult` — K selection results
- `estimation::EstimationResult` — Structural estimation at K*
- `elasticity_matrix::Matrix{Float64}` — J × J matrix; entry (j,i) is the unweighted mean over the markets in which both products are sold
- `elasticity_stats::DataFrame` — Per-nest elasticity statistics at the product level
- `elasticity_summary::NamedTuple` — Product-level and pooled statistics (own median, mean and SD; within- and across-nest cross means and SDs; K × K block matrix)
- `optimal_k::Int` — Selected number of groups
- `group_labels::Vector{Int}` — Final product-to-group assignments
- `price_stage` — `PriceStageResult` (or `nothing` for the reduced-form classifier)
- `cv` — Cross-validation results: `price` and `demand` fold tables, `G_selection`, `folds` (or `nothing`)

### Functions

#### High-Level Pipeline

```julia
ddnl(data::DDNLData; folds=nothing, references=Dict(), kwargs...) → DDNLResult
ddnl(data::DDNLData, opts::DDNLOptions; folds=nothing, references=Dict()) → DDNLResult
ddnl_from_df(df::DataFrame; y_col, price_col, product_col, market_col,
             share_col, x_cols, Z_cols | (iv_characteristics, iv_type, brand_col),
             folds, references, kwargs...) → DDNLResult
```

#### Instrument Construction

```julia
gandhi_houde_iv(df, characteristics, market_col, product_col; brand_col=nothing) → Matrix{Float64}
hausman_iv(df, price_col, product_col, market_col) → Vector{Float64}
build_instruments(df; characteristics, iv_type=:GH, price_col, product_col, market_col, brand_col) → Matrix{Float64}
```

**`gandhi_houde_iv`**: Computes GH instruments for each product-market-characteristic triple. With `brand_col` given, the instrument is the mean squared difference between the product's characteristic and those of the products of other brands in the same market (0 if no other brand is sold there). This is the specification of the paper. With `brand_col = nothing`, each product is its own brand and the mean runs over the other products in the market.

**`hausman_iv`**: Computes the leave-one-out mean price for each product across other markets. Uses prices of the same product in different markets as instruments for the current market price.

**`build_instruments`**: Calls `gandhi_houde_iv` (`iv_type = :GH`) or `hausman_iv` (`:hausman`). `ddnl_from_df` uses it when given `iv_characteristics` instead of `Z_cols`. Instruments that do not come from the data at hand are passed directly as `Z` (or `Z_cols`).

#### Classification (two-stage classifier with price groups)

```julia
price_stage(data, G, opts) → PriceStageResult
demand_stage(data, price, K, opts; reference=nothing) → ClassificationResult
classify_pricegroups(data, opts; G, K_range, references) → (PriceStageResult, Vector{ClassificationResult})
align_labels(labels, reference, K) → (labels_renamed, agreement)
cv_folds(J; n_folds=10, seed=20261110) → Vector{Int}
cv_price(data, folds, G_range, opts; only_folds=nothing) → (results, heldout_groups)
cv_demand(data, folds, G, heldout_groups, K_range, opts; only_folds=nothing) → DataFrame
cv_curve(results, :G or :K) → DataFrame (CV-MSE and held-out SSR)
select_g(cv_price_results) → (G_star, G_chord, G_pct, ...)
select_k_cv(cv_demand_results, data, classifications, opts) → ElbowResult
select_k_rule(k_vals, curve, sigma_ok) → ElbowResult
```

`only_folds` runs a subset of the folds (e.g. one fold per cluster job); stack the
result tables before `select_g` / `select_k_cv`.

#### Classification (earlier reduced-form classifier)

```julia
classify(data::DDNLData, opts::DDNLOptions, K::Int) → ClassificationResult
classify_all(data::DDNLData, opts::DDNLOptions) → Vector{ClassificationResult}
```

**`classify`**: Runs multi-start EM classification for a single K. Pre-generates all initial conditions (random and optionally k-means based), runs EM in parallel via `Threads.@threads`, and returns the solution with lowest SSR. Groups are sorted by ascending price coefficient.

**`classify_all`**: Runs `classify` for each K in `opts.K_range`.

#### Elbow Selection

```julia
find_elbow_chord(k_vals, ssr_vals) → (k_star, distances)
find_elbow_secondderiv(k_vals, ssr_vals) → (k_star, pct_drops, second_derivs)
select_k(classifications, data, opts) → ElbowResult
```

**`find_elbow_chord`**: Maximum perpendicular distance to chord method. Normalizes both axes to [0,1], computes perpendicular distance from each point to the line connecting endpoints, returns K with maximum distance.

**`find_elbow_secondderiv`**: Maximum deceleration method. Computes percentage SSR drop at each transition and the second derivative; returns K where deceleration is maximized.

**`select_k`**: Runs both elbow methods, validates candidates by checking IV σ ∈ (0,1), returns recommended K*.

#### Second-Step Estimation

```julia
second_step_estimate(data, gi, K, opts) → EstimationResult
ols_robust(Y, X) → (beta, se)
iv_2sls(Y, X, Z) → (beta, se)
```

**`second_step_estimate`**: Full second-step nested logit estimation. Builds the augmented regressor matrix [X_exo, (group_dummies), price, log_cond_prob], constructs instruments, and runs OLS + three IV specifications (price-only, group-only, full). Nesting parameters are recovered as σ_k = 1 - coefficient on log(s_{j|k}).

**`ols_robust`**: OLS with heteroskedasticity-robust (HC1) standard errors.

**`iv_2sls`**: Two-stage least squares with heteroskedasticity-robust standard errors (White sandwich estimator with the HC1 small-sample factor N/(N−P), as `Vcov.robust()` in FixedEffectModels, which the replication pipeline uses).

#### Elasticities

```julia
elasticity_summary(shares, gi, beta_price, sigma, J, M) → NamedTuple
compute_elasticities(shares, gi, beta_price, sigma, J, M) → Matrix{Float64}
elasticity_stats(summary) → DataFrame
aggregate_elasticities(summary) → NamedTuple
block_elasticity_dataframe(summary) → DataFrame
elasticity_dataframe(elas_mat) → DataFrame
```

Elasticities are computed market by market from the nested-logit formulas. Following Nevo (2001), each product's own elasticity and each pair's cross elasticity are first averaged across the markets in which the product, or both products, are sold. The summary statistics are then taken across products (own: median, mean, SD) and across ordered pairs (cross within and across nests: mean, SD), without weights. The pooled product–market convention of Miller and Weinberg (2017) is also returned under `pooled_*` names; it weights each product by the number of markets in which it is sold. The SDs measure dispersion, not sampling uncertainty.

**`elasticity_summary`**: Runs the market-by-market computation once and returns the J × J matrix together with the product-level and pooled statistics and the K × K block matrix of mean cross elasticities by (nest of j, nest of i).

**`compute_elasticities`**: The J × J matrix only; entry (j,i) is the unweighted mean over the markets in which both products are sold.

**`elasticity_stats`**: Per-nest statistics — number of products, own-price median, mean and SD across the nest's products, within-nest and across-nest mean cross elasticities over pairs, mean number of markets per product.

**`aggregate_elasticities`**: Overall statistics — own-price median, mean and SD across products; within- and across-nest cross means and SDs over pairs; the same under the pooled convention (`pooled_*`).

**`block_elasticity_dataframe`**: The K × K block matrix as a DataFrame.

**`elasticity_dataframe`**: Converts the J × J matrix to a labeled DataFrame.

#### Plotting

```julia
plot_elbow(elbow; style=:combined, save_path=nothing) → Plot
plot_elasticity_heatmap(elas_mat, gi; log_scale_cross=true, save_path=nothing) → Plot
plot_group_elasticities(stats_df; save_path=nothing) → Plot
```

**`plot_elbow`**: Generates elbow plots. Four styles available:
- `:chord` — Normalized 2D plot with perpendicular distance segments
- `:simple` — Raw SSR vs K with vertical line at K*
- `:derivative` — Two-panel: SSR curve + bar chart of % drops and second derivatives
- `:combined` — Single panel with vertical lines for both elbow candidates

**`plot_elasticity_heatmap`**: Heatmap of the J × J elasticity matrix, sorted by group membership. Group boundaries are marked with white lines. Off-diagonal elements use log₁₀ scale by default.

**`plot_group_elasticities`**: Grouped bar chart comparing own-price, within-cross, and across-cross elasticities by group.

#### Utility Functions

```julia
wmean(x, w) → Float64                           # weighted mean
wstd(x, w) → Float64                            # weighted standard deviation
wmedian(x, w) → Float64                         # weighted median
make_dummies(v) → (Matrix, categories)           # one-hot encoding (drops first)
make_market_fe(market_id, M) → SparseMatrix      # market fixed effects
labels_to_indicator(labels, K) → Matrix{Int}     # labels → one-hot matrix
indicator_to_labels(gi) → Vector{Int}            # one-hot matrix → labels
conditional_probs(shares, gi, J, M) → Vector     # within-nest log conditional shares
```

#### Balance Check

```julia
balance_check(data::DDNLData, opts::DDNLOptions) -> NamedTuple
```

Reports panel balance diagnostics: min/mean/max markets per product, and warns about missing data.

## Performance Tips

- **Use multiple threads.** The classification step parallelizes EM restarts across threads. Start Julia with:
  ```bash
  julia --threads=auto
  ```
  or set `JULIA_NUM_THREADS=8` in your environment.

- **Adjust `n_starts` to your problem size.** More restarts improve the chance of finding the global optimum but increase computation time. For small problems (J < 20), 100–500 starts suffice. For large problems (J > 50), use 2000+.

- **Start with a narrow `K_range`.** If you have a prior on K, restrict the range (e.g., `2:6`) to save time.

- **The EM algorithm uses sparse linear algebra.** Memory usage scales linearly with J × M × K, not cubically.

## Package Structure

```
ddnests/
├── Project.toml
├── README.md
├── LICENSE
├── tools/mirror_to_replication.sh  # generates the replication repo's Package/DataDrivenNests
├── src/
│   ├── ddnests.jl           # Main module, high-level API (ddnl, ddnl_from_df)
│   ├── types.jl             # All type definitions
│   ├── utils.jl             # Weighted stats, dummies, sparse helpers
│   ├── instruments.jl       # Gandhi-Houde and Hausman IV construction
│   ├── pricegroups.jl       # Two-stage classifier with price groups, cross-validation for G and K
│   ├── classification.jl    # Earlier reduced-form classifier (EM)
│   ├── elbow.jl             # Distance-elbow K selection
│   ├── estimation.jl        # Second-step OLS + IV estimation
│   ├── elasticities.jl      # Elasticity computation and statistics
│   └── plotting.jl          # Elbow plots and elasticity heatmaps
├── test/
│   ├── runtests.jl
│   ├── test_utils.jl
│   ├── test_instruments.jl
│   ├── test_classification.jl
│   ├── test_elbow.jl
│   ├── test_estimation.jl
│   ├── test_elasticities.jl
│   ├── test_pipeline.jl
│   └── test_pricegroups.jl
└── examples/
    ├── quickstart.jl              # Synthetic data end-to-end example
    ├── monte_carlo_example.jl     # Simulated data with K = 3 nests
    ├── beer_market_example.jl     # Paper baseline from the beer data
    ├── validate_pricegroups.jl    # Paper baseline step by step vs the pipeline
    └── legacy_reduced_form/       # Checks of the earlier reduced-form classifier
```

## Dependencies

| Package | Purpose |
|---------|---------|
| DataFrames, CSV | Data handling and file I/O |
| Statistics, StatsBase | Statistics helpers |
| LinearAlgebra, SparseArrays | Matrix operations |
| Clustering | K-means starting partitions |
| Distributions, Random | Random initialization |
| Plots, StatsPlots, Printf | Plots and printing |

## Citation

If you use this package in your research, please cite:

```
@unpublished{almagro_lai_manresa_ddn,
  title={Data-Driven Nests},
  author={Almagro, Milena and Lai, Kenneth H. and Manresa, Elena},
  year={2026},
  note={Working paper}
}
```

## License

MIT (see `LICENSE`).

# ============================================================================
# types.jl — Core data structures for ddnests.jl
# Developed by Milena Almagro and Juan Felipe Herrera.
# ============================================================================

"""
    DDNLData

User-facing input container for the DDNL estimation pipeline.

# Fields
- `Y::Vector{Float64}`: Dependent variable — log share ratio `log(s_j/s_0)`.
- `X::Matrix{Float64}`: Exogenous product characteristics (J*M × P).
- `prices::Vector{Float64}`: Observed prices (J*M × 1).
- `shares::Matrix{Float64}`: Market shares matrix (J × M).
- `product_id::Vector{Int}`: Product identifier for each observation.
- `market_id::Vector{Int}`: Market identifier for each observation.
- `Z::Matrix{Float64}`: Instrument matrix for price endogeneity (user-supplied; e.g., GH, Hausman, BLP-style).
- `J::Int`: Number of products.
- `M::Int`: Number of markets.
- `P::Int`: Number of exogenous characteristics (columns in X).
"""
mutable struct DDNLData
    Y::Vector{Float64}
    X::Matrix{Float64}
    prices::Vector{Float64}
    shares::Matrix{Float64}
    product_id::Vector{Int}
    market_id::Vector{Int}
    Z::Matrix{Float64}
    J::Int
    M::Int
    P::Int
end

"""
    DDNLOptions

Configuration for the DDNL estimation pipeline.

# Fields
- `method::Symbol`: Classifier. `:pricegroups` (default) is the paper's two-stage
  classifier with price groups (Section 4.1): a price stage with G price groups gives
  p̂, then the demand stage classifies products into K nests. `:kmeans` / `:em` is the
  earlier reduced-form classifier (one linear first stage for price), kept for the
  earlier versions of the paper.
- `G::Int`: Number of price groups (`:pricegroups`). `0` (default) chooses G by
  10-fold cross-validation on products over `G_range`.
- `G_range::UnitRange{Int}`: Values of G in the price-stage cross-validation (default `1:8`;
  the elbow uses G ≥ 2).
- `K::Int`: Number of nests. `0` (default) chooses K by the paper's rule (`k_selection`).
- `K_range::UnitRange{Int}`: Values of K classified on the full sample (default `1:10`).
- `K_cv_range::UnitRange{Int}`: Values of K in the demand-stage cross-validation
  (default `1:8`; the elbow uses K ≥ 2).
- `k_selection::Symbol`: How K (and G) are chosen when not fixed.
  `:out_of_sample_elbow` (default, the paper): elbow of the held-out MSE of a
  cross-validation on products; `:in_sample_elbow`: elbow of the full-sample SSR over
  `K_range` (faster; G must then be given).
- `cv_folds::Int`, `fold_seed::Int`: Product folds (default 10 folds, seed 20261110, the
  paper's folds).
- `n_starts::Int`: Floor of the number of random starts (default `2000`); the number used
  is max(G(P+M)·50, n_starts).
- `n_kmeans::Int`: k-means starting partitions per stage and G or K. `-1` (default) uses
  the method's default: 100 for `:pricegroups`, 0 for the reduced-form classifier.
- `pg_nsim::Int`: TESTING ONLY. If > 0, number of random starts instead of the rule.
- `tol::Float64`, `max_iter::Int`: EM tolerance and iterations (reduced-form classifier).
- `intercept_type::Symbol`: Intercepts in the second step — `:market`, `:baseline`, or `:none`.
- `group_dummies_utility::Bool`: Include K-1 group dummies in utility (default `false`).
- `verbose::Bool`: Print progress information (default `true`).
"""
mutable struct DDNLOptions
    K_range::UnitRange{Int}
    tol::Float64
    max_iter::Int
    n_starts::Int
    n_kmeans::Int
    method::Symbol
    intercept_type::Symbol
    group_dummies_utility::Bool
    verbose::Bool
    G::Int
    G_range::UnitRange{Int}
    K::Int
    K_cv_range::UnitRange{Int}
    k_selection::Symbol
    cv_folds::Int
    fold_seed::Int
    pg_nsim::Int
end

function DDNLOptions(;
    K_range = 1:10,
    tol = 1e-5,
    max_iter = 1000,
    n_starts = 2000,
    n_kmeans = -1,
    method = :pricegroups,
    intercept_type = :market,
    group_dummies_utility = false,
    verbose = true,
    G = 0,
    G_range = 1:8,
    K = 0,
    K_cv_range = 1:8,
    k_selection = :out_of_sample_elbow,
    cv_folds = 10,
    fold_seed = 20261110,
    pg_nsim = 0
)
    @assert method in (:pricegroups, :kmeans, :em) "method must be :pricegroups, :kmeans or :em"
    @assert intercept_type in (:market, :baseline, :none) "intercept_type must be :market, :baseline, or :none"
    @assert k_selection in (:in_sample_elbow, :out_of_sample_elbow) "k_selection must be :in_sample_elbow or :out_of_sample_elbow"
    DDNLOptions(K_range, tol, max_iter, n_starts, n_kmeans, method,
                intercept_type, group_dummies_utility, verbose,
                G, G_range, K, K_cv_range, k_selection, cv_folds, fold_seed, pg_nsim)
end

"""
    PriceStageResult

Price stage of the two-stage classifier (`method = :pricegroups`).

# Fields
- `G::Int`: Number of price groups.
- `groups::Vector{Int}`: Price group of each product (1..G, ordered by mean log price).
- `gamma::Matrix{Float64}`: G × P slopes on w = (X, Z).
- `kappa::Matrix{Float64}`: G × M price-group × market intercepts (NaN if the group has
  no product sold in the market).
- `ssr::Float64`: Sum of squared residuals of log price.
- `p_hat::Vector{Float64}`: Fitted log price (length J·M; NaN where the product is not sold).
- `r2::Float64`: R² of log price on p̂.
- `n_within::Int`, `n_runs::Int`: Starts within 0.1% of the best SSR, and starts run.
"""
mutable struct PriceStageResult
    G::Int
    groups::Vector{Int}
    gamma::Matrix{Float64}
    kappa::Matrix{Float64}
    ssr::Float64
    p_hat::Vector{Float64}
    r2::Float64
    n_within::Int
    n_runs::Int
end

"""
    ClassificationResult

Output from classification for a single value of K.

# Fields
- `k::Int`: Number of groups.
- `groups::Matrix{Int}`: Group indicator matrix (J × K), one-hot encoding.
- `group_labels::Vector{Int}`: Group assignment vector (J × 1), integer labels 1…K.
- `parameters::Vector{Float64}`: Estimated EM parameters at convergence.
- `ssr::Float64`: Sum of squared residuals at convergence.
- `converged::Bool`: Whether EM converged within tolerance.
- `n_iterations::Int`: Number of EM iterations used.
"""
mutable struct ClassificationResult
    k::Int
    groups::Matrix{Int}
    group_labels::Vector{Int}
    parameters::Vector{Float64}
    ssr::Float64
    converged::Bool
    n_iterations::Int
end

"""
    ElbowResult

Output from the distance-elbow k-selection procedure.

# Fields
- `k_chord::Int`: Optimal k via maximum perpendicular distance to chord.
- `k_secondderiv::Int`: Percentage-drop elbow: the k maximising d(k) − d(k+1), d(k) = [v(k−1) − v(k)]/v(k−1) (`find_elbow_secondderiv`).
- `k_star::Int`: Recommended k (validated against IV sigma constraints).
- `ssr_by_k::Vector{Float64}`: SSR values indexed by k.
- `k_values::Vector{Int}`: Corresponding k values.
- `distances::Vector{Float64}`: Perpendicular distances for chord method.
"""
mutable struct ElbowResult
    k_chord::Int
    k_secondderiv::Int
    k_star::Int
    ssr_by_k::Vector{Float64}
    k_values::Vector{Int}
    distances::Vector{Float64}
end

"""
    EstimationResult

Output from second-step nested logit estimation.

# Fields
- `k::Int`: Number of groups used.
- `beta_OLS::Vector{Float64}`: OLS coefficient estimates.
- `se_OLS::Vector{Float64}`: OLS heteroskedasticity-robust standard errors.
- `beta_IV::Vector{Float64}`: IV (2SLS) coefficient estimates.
- `se_IV::Vector{Float64}`: IV heteroskedasticity-robust standard errors.
- `sigma::Vector{Float64}`: Nesting parameters (one per group), transformed as `1 - coef`.
- `sigma_se::Vector{Float64}`: Standard errors of nesting parameters.
- `coef_names::Vector{String}`: Names of coefficients.
- `iv_spec::Symbol`: IV specification used (`:full`: price and within-nest share instruments).
"""
mutable struct EstimationResult
    k::Int
    beta_OLS::Vector{Float64}
    se_OLS::Vector{Float64}
    beta_IV::Vector{Float64}
    se_IV::Vector{Float64}
    sigma::Vector{Float64}
    sigma_se::Vector{Float64}
    coef_names::Vector{String}
    iv_spec::Symbol
end

"""
    DDNLResult

Complete output from the `ddnl()` pipeline.

# Fields
- `data::DDNLData`: Input data (with instruments attached).
- `options::DDNLOptions`: Configuration used.
- `classifications::Vector{ClassificationResult}`: Classification results for each k in K_range.
- `elbow::ElbowResult`: K-selection results.
- `estimation::EstimationResult`: Second-step estimation at optimal k*.
- `elasticity_matrix::Matrix{Float64}`: J×J matrix; entry (j,i) is the unweighted mean over the
  markets in which both products are sold.
- `elasticity_stats::DataFrames.DataFrame`: Per-nest elasticity statistics at the product level
  (see `elasticity_stats`).
- `elasticity_summary::NamedTuple`: Product-level statistics (own median, mean and SD; within-
  and across-nest cross means and SDs; K×K block matrix) and the pooled product–market
  statistics under `pooled_*`; see `elasticity_summary`.
- `optimal_k::Int`: Selected number of groups.
- `group_labels::Vector{Int}`: Final product-to-group assignments (J × 1).
- `price_stage`: `PriceStageResult` (`:pricegroups`), or `nothing`.
- `cv`: Cross-validation results (`NamedTuple` with `price`, `demand`, `G_selection`
  and `folds`), or `nothing` when G and K were not chosen by cross-validation.
"""
mutable struct DDNLResult
    data::DDNLData
    options::DDNLOptions
    classifications::Vector{ClassificationResult}
    elbow::ElbowResult
    estimation::EstimationResult
    elasticity_matrix::Matrix{Float64}
    elasticity_stats::DataFrames.DataFrame
    elasticity_summary::NamedTuple
    optimal_k::Int
    group_labels::Vector{Int}
    price_stage::Union{Nothing,PriceStageResult}
    cv::Union{Nothing,NamedTuple}
end

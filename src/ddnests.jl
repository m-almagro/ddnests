# ============================================================================
# ddnests.jl — Data-Driven Nested Logit estimation package
#
# Implements the DDNL methodology: jointly estimates the nesting structure
# and parameters of nested logit demand models from market-level data.
# The default procedure is the paper's: two-stage classifier with price groups
# (price stage, then demand stage), G and K chosen by 10-fold cross-validation
# on products, second-step nested logit IV at K*, Nevo (2001) elasticities.
# ============================================================================

module ddnests

using LinearAlgebra, SparseArrays, Statistics, Random, DataFrames, CSV
using Distributions, StatsBase, Plots, Printf
using Clustering: kmeans

# --------------------------------------------------------------------------
# Source files
# --------------------------------------------------------------------------
include("types.jl")
include("utils.jl")
include("instruments.jl")
include("classification.jl")
include("elbow.jl")
include("estimation.jl")
include("pricegroups.jl")
include("elasticities.jl")
include("plotting.jl")

# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------

# Types
export DDNLData, DDNLOptions, PriceStageResult, ClassificationResult, ElbowResult, EstimationResult, DDNLResult

# Main pipeline
export ddnl, ddnl_from_df

# Instruments (utility helpers — user calls these to build Z before passing to DDNLData)
export gandhi_houde_iv, hausman_iv

# Classification: two-stage classifier with price groups (the paper's baseline)
export price_stage, demand_stage, classify_pricegroups, align_labels
export cv_folds, cv_price, cv_demand, cv_curve, select_g, select_k_cv, select_k_rule

# Classification: earlier reduced-form classifier
export classify, classify_all

# Elbow
export find_elbow_chord, find_elbow_secondderiv, select_k

# Estimation
export second_step_estimate, ols_robust, iv_2sls

# Elasticities
export elasticity_summary, compute_elasticities, elasticity_stats, aggregate_elasticities,
       block_elasticity_dataframe, elasticity_dataframe

# Plotting
export plot_elbow, plot_elasticity_heatmap, plot_group_elasticities

# Utilities
export wmean, wstd, wmedian, make_dummies, make_market_fe
export labels_to_indicator, indicator_to_labels, conditional_probs

# Balance check
export balance_check

# --------------------------------------------------------------------------
# Balance Check
# --------------------------------------------------------------------------

"""
    balance_check(data::DDNLData, opts::DDNLOptions)

Check panel balance and report missing data statistics.
Prints diagnostics about product coverage across markets and missing observations.
"""
function balance_check(data::DDNLData, opts::DDNLOptions)
    J, M = data.J, data.M
    Y = data.Y

    # Count how many markets each product appears in (non-zero Y)
    markets_per_product = zeros(Int, J)
    for j in 1:J
        rows = ((j-1)*M+1):(j*M)
        markets_per_product[j] = sum(Y[rows] .!= 0)
    end

    min_mkts = minimum(markets_per_product)
    mean_mkts = mean(markets_per_product)
    max_mkts = maximum(markets_per_product)

    if opts.verbose
        println("  Panel balance: min=$(min_mkts), mean=$(round(mean_mkts, digits=1)), max=$(max_mkts) markets per product")
    end

    if min_mkts < 2
        n_problematic = sum(markets_per_product .< 2)
        println("  WARNING: $(n_problematic) product(s) appear in fewer than 2 markets. Classification may be unreliable for these products.")
    end

    # Check for missing/zero values in Y
    n_missing = sum(Y .== 0)
    if n_missing > 0
        if opts.verbose
            println("  ⚠ Warning: Unbalanced panel detected ($(n_missing) missing observations). Missing values are treated as absent from those markets for ALL variables.")
        end
    end

    return (min_markets=min_mkts, mean_markets=mean_mkts, max_markets=max_mkts, n_missing=n_missing)
end

# --------------------------------------------------------------------------
# High-level API
# --------------------------------------------------------------------------

"""
    ddnl(data::DDNLData; folds=nothing, references=Dict(), kwargs...)

Run the full DDNL pipeline. With the default options this is the paper's procedure:

1. Price stage (G price groups) → p̂. G* by 10-fold cross-validation on products
   (larger of the chord and percentage-drop elbows of the held-out MSE, G ≥ 2).
2. Demand stage (K nests on p̂ and X) on the full sample, K = 1..10.
3. K* by cross-validation at G*: chord and percentage-drop elbows of the held-out MSE
   (K ≥ 2); a candidate is dropped if the full-sample IV σ at that K is outside (0, 1);
   K* = the largest remaining candidate.
4. Second-step nested logit at K* (observed log price instrumented by `Z`, market
   fixed effects, nest-share instruments over the products sold in each market).
5. Elasticities (Nevo 2001 convention; pooled statistics also returned).

`G` and `K` fix the number of price groups and nests (skipping the corresponding
cross-validation); `k_selection = :in_sample_elbow` chooses K on the full-sample SSR instead.
The cross-validation is expensive (the paper's took about 3 hours on 160 cores).

# Keyword arguments
- `folds`: fold of each product (default: `cv_folds(J)`, the paper's rule).
- `references`: `Dict(K => labels)` to rename the nests at K to match reference labels.
- `kwargs...`: passed to `DDNLOptions` (e.g. `G=4`, `K=4`).

# Example
```julia
result = ddnl(data; G=4, K=4)          # fixed G and K: price stage, demand stage, second step
result = ddnl(data)                    # paper procedure, G and K by cross-validation
println(result.optimal_k, " ", result.estimation.sigma)
```
"""
function ddnl(data::DDNLData; folds=nothing, references::AbstractDict=Dict{Int,Vector{Int}}(), kwargs...)
    opts = DDNLOptions(; kwargs...)
    return _ddnl_run(data, opts; folds=folds, references=references)
end

"""
    ddnl(data::DDNLData, opts::DDNLOptions; folds=nothing, references=Dict())

Run the full DDNL pipeline with explicit options.
"""
function ddnl(data::DDNLData, opts::DDNLOptions; folds=nothing, references::AbstractDict=Dict{Int,Vector{Int}}())
    return _ddnl_run(data, opts; folds=folds, references=references)
end

function _ddnl_run(data::DDNLData, opts::DDNLOptions; folds=nothing, references::AbstractDict=Dict{Int,Vector{Int}}())
    opts.verbose && println("=" ^ 60)
    opts.verbose && println("ddnests.jl — DDNL Estimation Pipeline")
    opts.verbose && println("=" ^ 60)
    opts.verbose && println("Products: $(data.J), Markets: $(data.M), Characteristics: $(data.P)")
    opts.verbose && println("Classifier: $(opts.method), K selection: $(opts.k_selection)")
    opts.verbose && println("-" ^ 60)

    # Balance check (before classification)
    opts.verbose && println("\n[Pre-check] Panel balance diagnostics...")
    balance_check(data, opts)

    price = nothing
    cv = nothing
    if opts.method == :pricegroups
        D = pg_data(data)
        folds_v = folds === nothing ? cv_folds(data.J; n_folds=opts.cv_folds, seed=opts.fold_seed) : Vector{Int}(folds)
        need_cv_g = opts.G == 0
        need_cv_k = opts.K == 0 && opts.k_selection == :out_of_sample_elbow
        need_cv_g && opts.k_selection == :in_sample_elbow &&
            error("k_selection = :in_sample_elbow needs a fixed number of price groups G (the price stage has no in-sample rule).")

        # Step 1: price groups
        cvp = nothing
        g_sel = nothing
        if need_cv_g
            opts.verbose && println("\n[Step 1/5] Price stage: G by $(length(unique(folds_v)))-fold cross-validation, G ∈ $(opts.G_range)...")
            cvp = cv_price(data, folds_v, opts.G_range, opts; D=D)
            g_sel = select_g(cvp.results)
            G = g_sel.G_star
            opts.verbose && println("  Chord elbow G = $(g_sel.G_chord), percentage-drop elbow G = $(g_sel.G_pct)  →  G* = $G")
        else
            G = opts.G
            opts.verbose && println("\n[Step 1/5] Price stage: G = $G (fixed)")
        end
        price = price_stage(data, G, opts; D=D)

        # Step 2: nests on the full sample
        opts.verbose && println("\n[Step 2/5] Demand stage on the full sample, K ∈ $(opts.K_range)...")
        classifications = ClassificationResult[]
        for K in opts.K_range
            push!(classifications, demand_stage(data, price, K, opts; reference=get(references, K, nothing), D=D))
        end

        # Step 3: K*
        cvd = nothing
        if opts.K != 0
            k_star = opts.K
            any(c -> c.k == k_star, classifications) ||
                push!(classifications, demand_stage(data, price, k_star, opts; reference=get(references, k_star, nothing), D=D))
            elbow = ElbowResult(k_star, k_star, k_star, Float64[], Int[], Float64[])
            opts.verbose && println("\n[Step 3/5] K = $k_star (fixed)")
        elseif need_cv_k
            opts.verbose && println("\n[Step 3/5] K by cross-validation at G = $G, K ∈ $(opts.K_cv_range)...")
            if cvp === nothing || !haskey(cvp.heldout_groups, (first(unique(folds_v)), G))
                cvp_g = cv_price(data, folds_v, G:G, opts; D=D)
                groups_g = cvp_g.heldout_groups
            else
                groups_g = cvp.heldout_groups
            end
            cvd = cv_demand(data, folds_v, G, groups_g, opts.K_cv_range, opts; D=D)
            elbow = select_k_cv(cvd, data, classifications, opts)
        else
            opts.verbose && println("\n[Step 3/5] K by the elbow of the full-sample SSR...")
            cl2 = filter(c -> c.k >= 2, classifications)
            elbow = select_k_rule([c.k for c in cl2], [c.ssr for c in cl2],
                                  k -> _sigma_ok(k, data, classifications, opts))
        end
        if opts.K == 0
            opts.verbose && println("  Chord elbow K = $(elbow.k_chord), percentage-drop elbow K = $(elbow.k_secondderiv)  →  K* = $(elbow.k_star)")
        end
        if cvp !== nothing || cvd !== nothing
            cv = (price=cvp === nothing ? nothing : cvp.results, demand=cvd, G_selection=g_sel, folds=folds_v)
        end
    else
        # Earlier reduced-form classifier
        opts.verbose && println("\n[Step 1/5] Classification (reduced-form classifier)...")
        if first(opts.K_range) < 2      # the reduced-form classifier and its elbow use K = 2..
            opts = deepcopy(opts)
            opts.K_range = 2:last(opts.K_range)
        end
        classifications = classify_all(data, opts)
        opts.verbose && println("\n[Step 3/5] Selecting optimal K...")
        elbow = select_k(classifications, data, opts)
        opts.verbose && println("  Chord method: K = $(elbow.k_chord), 2nd derivative: K = $(elbow.k_secondderiv), K* = $(elbow.k_star)")
    end

    # Step 4: Second-step estimation at K*
    opts.verbose && println("\n[Step 4/5] Second-step estimation (K=$(elbow.k_star))...")
    cr_star = classifications[findfirst(c -> c.k == elbow.k_star, classifications)]
    estimation = second_step_estimate(data, cr_star.groups, elbow.k_star, opts)
    opts.verbose && println("  IV specification: $(estimation.iv_spec)")
    opts.verbose && println("  Nesting parameters (σ): $(round.(estimation.sigma, digits=4))")

    # Step 5: Elasticities
    opts.verbose && println("\n[Step 5/5] Computing elasticities...")
    price_idx = findfirst(==("price"), estimation.coef_names)
    beta_price = estimation.beta_IV[price_idx]

    # Market-by-market elasticities. Following Nevo (2001), each product's (pair's) elasticity
    # is averaged across its markets first; statistics are then taken across products and pairs
    # without weights. The pooled-cell convention of Miller and Weinberg (2017) is also returned
    # (`pooled_*`). Same definitions as the replication pipeline.
    summary = elasticity_summary(data.shares, cr_star.groups, beta_price,
                                 estimation.sigma, data.J, data.M)
    elas_mat = summary.mat
    elas_stats_df = elasticity_stats(summary)
    agg = aggregate_elasticities(summary)

    opts.verbose && println("  Own-price elasticity across $(agg.own_n) products: median $(round(agg.own_median, digits=4)), mean $(round(agg.own_mean, digits=4)) (sd $(round(agg.own_sd, digits=4)))")
    opts.verbose && println("  Pooled over $(agg.pooled_own_n) product-market cells: median $(round(agg.pooled_own_median, digits=4)), mean $(round(agg.pooled_own_mean, digits=4))")
    opts.verbose && println("  Mean cross-price elasticity, within nest: $(round(agg.within_mean, digits=6)) (sd $(round(agg.within_sd, digits=6)))")
    opts.verbose && println("  Mean cross-price elasticity, across nests: $(round(agg.across_mean, digits=6)) (sd $(round(agg.across_sd, digits=6)))")
    opts.verbose && println("\n" * "=" ^ 60)
    opts.verbose && println("DDNL estimation complete.")
    opts.verbose && println("=" ^ 60)

    return DDNLResult(
        data, opts, classifications, elbow, estimation,
        elas_mat, elas_stats_df, summary, elbow.k_star, cr_star.group_labels,
        price, cv
    )
end

"""
    ddnl_from_df(df::DataFrame;
                 y_col::Symbol = :y,
                 price_col::Symbol = :log_price,
                 product_col::Symbol = :product_id,
                 market_col::Symbol = :market_id,
                 share_col::Symbol = :market_share,
                 x_cols::Vector{Symbol} = Symbol[],
                 Z_cols::Vector{Symbol} = Symbol[],
                 folds = nothing, references = Dict(),
                 kwargs...)

Convenience constructor: build `DDNLData` from a DataFrame and run the full pipeline.

# Arguments
- `df`: Panel data with one row per product-market observation.
- `y_col`: Column with dependent variable `log(s_j/s_0)`.
- `price_col`: Column with (log) prices.
- `product_col`: Column with product identifiers.
- `market_col`: Column with market identifiers.
- `share_col`: Column with market shares.
- `x_cols`: Columns with exogenous product characteristics.
- `Z_cols`: Columns in the DataFrame that form the instrument matrix for price endogeneity
  (in the paper: Gandhi-Houde instruments over competing brands, `gandhi_houde_iv(...; brand_col)`).
- `folds`, `references`: as in `ddnl`.
- `kwargs...`: Passed to `DDNLOptions`.

# Returns
- `DDNLResult`

# Example
```julia
# First build instruments (e.g., using gandhi_houde_iv helper)
df.gh_iv1, df.gh_iv2 = eachcol(gandhi_houde_iv(df, [:log_size, :log_qty], :market_id, :product_id))

result = ddnl_from_df(df;
    y_col = :log_share_ratio,
    price_col = :log_price,
    product_col = :product,
    market_col = :market,
    share_col = :share,
    x_cols = [:log_size, :log_quantity],
    Z_cols = [:gh_iv1, :gh_iv2],
    G = 4, K = 4          # omit to choose G and K by cross-validation (the paper)
)
```
"""
function ddnl_from_df(df::DataFrame;
                      y_col::Symbol = :y,
                      price_col::Symbol = :log_price,
                      product_col::Symbol = :product_id,
                      market_col::Symbol = :market_id,
                      share_col::Symbol = :market_share,
                      x_cols::Vector{Symbol} = Symbol[],
                      Z_cols::Vector{Symbol} = Symbol[],
                      folds = nothing,
                      references::AbstractDict = Dict{Int,Vector{Int}}(),
                      kwargs...)

    # Extract options
    opts = DDNLOptions(; kwargs...)

    # Sort data by product, then market
    products = sort(unique(df[!, product_col]))
    markets = sort(unique(df[!, market_col]))
    J = length(products)
    M = length(markets)

    # Create product/market integer mappings
    prod_map = Dict(p => i for (i, p) in enumerate(products))
    mkt_map = Dict(m => i for (i, m) in enumerate(markets))

    # Sort DataFrame
    df_sorted = sort(df, [product_col, market_col])

    # Build arrays
    Y = Vector{Float64}(df_sorted[!, y_col])
    prices = Vector{Float64}(df_sorted[!, price_col])
    product_ids = [prod_map[p] for p in df_sorted[!, product_col]]
    market_ids = [mkt_map[m] for m in df_sorted[!, market_col]]

    # Exogenous characteristics
    if isempty(x_cols)
        error("Must specify at least one exogenous characteristic column via `x_cols`.")
    end
    X = Matrix{Float64}(df_sorted[!, x_cols])
    P = length(x_cols)

    # Market shares (J × M matrix)
    shares = zeros(J, M)
    for row in 1:nrow(df_sorted)
        j = product_ids[row]
        m = market_ids[row]
        shares[j, m] = df_sorted[row, share_col]
    end

    # Extract instrument matrix from DataFrame columns
    if isempty(Z_cols)
        error("Must specify instrument columns via `Z_cols`. Use gandhi_houde_iv() or hausman_iv() to build instruments first, then add them as columns to your DataFrame.")
    end
    Z = Matrix{Float64}(df_sorted[!, Z_cols])

    data = DDNLData(Y, X, prices, shares, product_ids, market_ids,
                    Z, J, M, P)

    return ddnl(data, opts; folds=folds, references=references)
end

end # module

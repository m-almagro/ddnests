# ============================================================================
# elasticities.jl — Nested logit elasticity computation and statistics
# Developed by Milena Almagro and Juan Felipe Herrera.
# ============================================================================

using LinearAlgebra, Statistics, DataFrames

"""
    elasticity_summary(shares::Matrix{Float64}, gi::AbstractMatrix, beta_price::Float64,
                       sigma::Vector{Float64}, J::Int, M::Int)

Compute the market-by-market nested-logit elasticity matrices and summarize them.

For every market `m` the J × J matrix `E_m[j,i] = ∂log s_jm / ∂log p_im` is computed from the
market-`m` shares and within-nest shares:

**Own-price** (product j with respect to its own price):

    E_m[j,j] = (β_p / σ_g) * [1 - σ_g * s_jm - (1 - σ_g) * s_{j|g,m}]

**Cross-price**, i in the same nest g as j:

    E_m[j,i] = β_p * [(1 - 1/σ_g) * s_{i|g,m} - s_im]

**Cross-price**, i in a different nest:

    E_m[j,i] = -β_p * s_im

Prices enter utility in logs, so these are elasticities with respect to log price.

Following Nevo (2001), each entry is first averaged across the markets in which both products
are sold (unweighted), giving the J × J matrix `mat` (0 when there is no common market). The
reported statistics are then taken across products and across ordered pairs of products,
without weights:
- own    : median, mean and SD of `mat[j,j]` over products sold in at least one market;
- within : mean and SD of `mat[j,i]` over ordered pairs i ≠ j in the same nest with a common market;
- across : mean and SD of `mat[j,i]` over ordered pairs in different nests with a common market.

The alternative of Miller and Weinberg (2017), which pools all product–market cells, is also
returned under the `pooled_` names. It weights each product by the number of markets in which it
is sold, so the two means differ when market coverage differs across nests.

This mirrors `elasticity_summary()` in the replication pipeline (code/julia/MC_functions.jl).

# Returns
A `NamedTuple` with fields
- `mat`: J × J matrix of elasticities averaged over common markets.
- `n_common`: J × J matrix with the number of markets in which both products are sold.
- `nest_of`, `sold`: nest index of each product; whether the product is sold in some market.
- `own_prod`: J-vector of product-level own elasticities (`diag(mat)`).
- `own_median`, `own_mean`, `own_sd`, `own_n`.
- `within_mean`, `within_sd`, `within_n`; `across_mean`, `across_sd`, `across_n`.
- `block_mean`, `block_n`: K × K mean cross elasticity over pairs by (nest of j, nest of i).
- `pooled_own_median`, `pooled_own_mean`, `pooled_own_sd`, `pooled_own_n`,
  `pooled_within_mean`, `pooled_within_sd`, `pooled_across_mean`, `pooled_across_sd`.
The SDs are standard deviations across products, pairs or cells (dispersion), not standard errors.
"""
function elasticity_summary(shares::Matrix{Float64}, gi::AbstractMatrix, beta_price::Float64,
                            sigma::Vector{Float64}, J::Int, M::Int)
    K = size(gi, 2)

    # Within-nest shares s_{j|k,m} = s_jm / Σ_{i∈k} s_im (0 when the nest has no sales in m)
    nest_share = gi' * shares                       # K × M
    denom = gi * nest_share                         # J × M, nest share of product j's nest
    cond_prob_mat = [d > 0 ? s / d : 0.0 for (s, d) in zip(shares, denom)]

    sigma_vec = gi * sigma                          # J
    present = shares .> 0                           # J × M
    same_nest = gi * gi'                            # J × J
    nest_of = [findfirst(==(1), gi[j, :]) for j in 1:J]
    members = [findall(gi[:, k] .== 1) for k in 1:K]

    mat = zeros(J, J)
    n_common = zeros(Int, J, J)
    own_cells = Float64[]; sizehint!(own_cells, J * M)
    pooled_sum = zeros(K, K); pooled_sumsq = zeros(K, K); pooled_n = zeros(Int, K, K)

    for j in 1:J
        kj = nest_of[j]
        E_j = (((1 .- 1 ./ sigma_vec) .* same_nest[:, j]) .* cond_prob_mat .- shares) .* beta_price
        sigma_j = sigma_vec[j]
        E_j[j, :] = (1 / sigma_j) .* (1 .- sigma_j .* shares[j, :] .- (1 - sigma_j) .* cond_prob_mat[j, :]) .* beta_price

        both = present .& present[j, :]'            # J × M, both j and i sold in m
        num = sum(E_j .* both, dims=2)
        den = vec(sum(both, dims=2))
        mat[j, :] = [d > 0 ? n / d : 0.0 for (n, d) in zip(num, den)]
        n_common[j, :] = den

        append!(own_cells, E_j[j, present[j, :]])
        both[j, :] .= false
        for l in 1:K
            rows_l = members[l]
            vals = E_j[rows_l, :][both[rows_l, :]]
            pooled_sum[kj, l] += sum(vals)
            pooled_sumsq[kj, l] += sum(abs2, vals)
            pooled_n[kj, l] += length(vals)
        end
    end

    # Product-level statistics (Nevo convention)
    sold = [n_common[j, j] > 0 for j in 1:J]
    own_prod = [mat[j, j] for j in 1:J]
    own_vals = own_prod[sold]
    offdiag = .!(Matrix{Bool}(I, J, J))
    has_common = n_common .> 0
    within_mask = (same_nest .== 1) .& offdiag .& has_common
    across_mask = (same_nest .== 0) .& has_common
    stats(v) = isempty(v) ? (NaN, NaN, 0) : (mean(v), std(v, corrected=false), length(v))
    within_mean, within_sd, within_n = stats(mat[within_mask])
    across_mean, across_sd, across_n = stats(mat[across_mask])
    block_mean = [begin
                      msk = has_common[members[k], members[l]]
                      if k == l
                          msk = msk .& offdiag[members[k], members[l]]
                      end
                      v = mat[members[k], members[l]][msk]
                      isempty(v) ? NaN : mean(v)
                  end for k in 1:K, l in 1:K]
    block_n = [begin
                   msk = has_common[members[k], members[l]]
                   k == l ? count(msk .& offdiag[members[k], members[l]]) : count(msk)
               end for k in 1:K, l in 1:K]

    # Pooled statistics (Miller–Weinberg convention)
    pooled(s, s2, n) = n > 0 ? (s / n, sqrt(max(s2 / n - (s / n)^2, 0.0))) : (NaN, NaN)
    diag_idx = [(k, k) for k in 1:K]
    off_idx = [(k, l) for k in 1:K for l in 1:K if k != l]
    p_within_mean, p_within_sd = pooled(sum(pooled_sum[k, l] for (k, l) in diag_idx),
                                        sum(pooled_sumsq[k, l] for (k, l) in diag_idx),
                                        sum(pooled_n[k, l] for (k, l) in diag_idx))
    p_across_mean, p_across_sd = pooled(sum(pooled_sum[k, l] for (k, l) in off_idx),
                                        sum(pooled_sumsq[k, l] for (k, l) in off_idx),
                                        sum(pooled_n[k, l] for (k, l) in off_idx))

    own_stat(f) = isempty(own_vals) ? NaN : f(own_vals)
    cell_stat(f) = isempty(own_cells) ? NaN : f(own_cells)
    return (mat=mat, n_common=n_common, nest_of=nest_of, sold=sold,
            own_prod=own_prod,
            own_median=own_stat(median), own_mean=own_stat(mean),
            own_sd=own_stat(v -> std(v, corrected=false)), own_n=length(own_vals),
            within_mean=within_mean, within_sd=within_sd, within_n=within_n,
            across_mean=across_mean, across_sd=across_sd, across_n=across_n,
            block_mean=block_mean, block_n=block_n,
            pooled_own_median=cell_stat(median), pooled_own_mean=cell_stat(mean),
            pooled_own_sd=cell_stat(v -> std(v, corrected=false)), pooled_own_n=length(own_cells),
            pooled_within_mean=p_within_mean, pooled_within_sd=p_within_sd,
            pooled_across_mean=p_across_mean, pooled_across_sd=p_across_sd)
end

"""
    compute_elasticities(shares::Matrix{Float64}, gi::AbstractMatrix, beta_price::Float64,
                         sigma::Vector{Float64}, J::Int, M::Int)

J × J elasticity matrix; entry (j,i) is the unweighted mean of the market-level elasticity
`∂log s_jm / ∂log p_im` over the markets in which both products are sold. See
[`elasticity_summary`](@ref) for the formulas and the summary statistics.
"""
function compute_elasticities(shares::Matrix{Float64}, gi::AbstractMatrix, beta_price::Float64,
                              sigma::Vector{Float64}, J::Int, M::Int)
    return elasticity_summary(shares, gi, beta_price, sigma, J, M).mat
end

"""
    elasticity_stats(summary::NamedTuple)

Per-nest elasticity statistics from the output of [`elasticity_summary`](@ref), at the product
level (each product's or pair's elasticity averaged across its markets first), without weights.

# Returns
- `DataFrame` with columns `group`, `n_products`, `own_median`, `own_mean`, `own_sd`,
  `within_cross` (mean over ordered pairs of distinct products in the nest), `across_cross`
  (mean over pairs with the second product in another nest), `markets_per_product`.
"""
function elasticity_stats(summary::NamedTuple)
    K = size(summary.block_mean, 1)
    J = length(summary.nest_of)
    rows = []
    for g in 1:K
        idx = [j for j in 1:J if summary.nest_of[j] == g && summary.sold[j]]
        isempty(idx) && continue
        own = summary.own_prod[idx]
        others = [i for i in 1:J if summary.nest_of[i] != g]
        sub = summary.mat[idx, others]
        msk = summary.n_common[idx, others] .> 0
        across = any(msk) ? mean(sub[msk]) : NaN
        push!(rows, (group=g, n_products=length(idx),
                     own_median=median(own), own_mean=mean(own), own_sd=std(own, corrected=false),
                     within_cross=summary.block_mean[g, g], across_cross=across,
                     markets_per_product=mean(summary.n_common[j, j] for j in idx)))
    end
    return DataFrame(rows)
end

"""
    aggregate_elasticities(summary::NamedTuple)

Overall elasticity statistics from the output of [`elasticity_summary`](@ref): product-level
(Nevo convention) under the plain names, pooled product–market cells (Miller–Weinberg
convention) under the `pooled_` names.

# Returns
- `NamedTuple` with `own_median`, `own_mean`, `own_sd`, `own_n`, `within_mean`, `within_sd`,
  `within_n`, `across_mean`, `across_sd`, `across_n`, and the corresponding `pooled_*` fields.
  SDs are standard deviations across products, pairs or cells (dispersion), not standard errors.
"""
function aggregate_elasticities(summary::NamedTuple)
    return (own_median=summary.own_median, own_mean=summary.own_mean, own_sd=summary.own_sd,
            own_n=summary.own_n,
            within_mean=summary.within_mean, within_sd=summary.within_sd, within_n=summary.within_n,
            across_mean=summary.across_mean, across_sd=summary.across_sd, across_n=summary.across_n,
            pooled_own_median=summary.pooled_own_median, pooled_own_mean=summary.pooled_own_mean,
            pooled_own_sd=summary.pooled_own_sd, pooled_own_n=summary.pooled_own_n,
            pooled_within_mean=summary.pooled_within_mean, pooled_within_sd=summary.pooled_within_sd,
            pooled_across_mean=summary.pooled_across_mean, pooled_across_sd=summary.pooled_across_sd)
end

"""
    block_elasticity_dataframe(summary::NamedTuple)

K × K block matrix of mean cross elasticities over pairs as a DataFrame. Row: nest of the
product whose demand responds; column `price_nest_l`: nest of the product whose price changes.
"""
function block_elasticity_dataframe(summary::NamedTuple)
    K = size(summary.block_mean, 1)
    df = DataFrame(nest_j=1:K)
    for l in 1:K
        df[!, Symbol("price_nest_$l")] = summary.block_mean[:, l]
    end
    return df
end

"""
    elasticity_dataframe(elas_mat::Matrix{Float64})

Convert a J × J elasticity matrix to a DataFrame with product indices and column names `E_j1`, `E_j2`, etc.
"""
function elasticity_dataframe(elas_mat::Matrix{Float64})
    J = size(elas_mat, 1)
    colnames = ["product"; ["E_j$k" for k in 1:J]...]
    df = DataFrame(hcat(collect(1:J), elas_mat), Symbol.(colnames))
    return df
end

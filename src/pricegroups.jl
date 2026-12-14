# ============================================================================
# pricegroups.jl — Two-stage classifier with price groups (the paper's baseline)
# Developed by Milena Almagro and Juan Felipe Herrera.
#
# Section 4.1 of the draft, (eq:proj)-(eq:class2):
#
#   price stage : p_jm = γ^{g(j)}' w_jm + κ_{g(j)m} + ω_jm,   w = (x, z)
#   demand stage: y_jm = β^{k(j)}' (p̂_jm, x_jm) + λ_{k(j)m} + v_jm
#
# Both stages are the same grouped fixed-effects (GFE) least-squares problem:
# group-specific slopes, group × market intercepts, and each product assigned to
# the group with the smallest sum of squared residuals over the markets where it
# is sold. Only product-markets with the product sold (y ≠ 0) enter.
#
# Starting partitions (Section 4.3.2): max(G(P+M)·50, 2000) random partitions plus
# `n_kmeans` partitions from k-means on product-level regression coefficients.
# G (price groups) and K (nests) are chosen by 10-fold cross-validation on
# products (Section 4.3.1).
#
# Port of the replication pipeline, function by function:
#   code/julia/functions_pricegroups.jl      (pg_* functions below)
#   code/julia/3_group_classifier_pricegroups.jl (price_stage, demand_stage, classify_pricegroups)
#   code/julia/4f_cv_pricegroups.jl          (cv_folds, cv_price, cv_demand, select_g, select_k_cv)
# Same random seeds, so the package reproduces the pipeline's partitions exactly.
# ============================================================================

using LinearAlgebra, Random, Statistics, DataFrames
using Random: Xoshiro
using Clustering: kmeans

# ─────────────────────────────────────────────────────────────────────────────
# Panel of present rows
# ─────────────────────────────────────────────────────────────────────────────

"""
    PGPanel

Present rows of a (product, market) panel, sorted by product then market.
`prod` holds product indices 1..J and `mkt` market indices 1..M of each row;
`rows[j]` is the range of rows of product j (empty if j has none).
"""
struct PGPanel
    prod::Vector{Int}
    mkt::Vector{Int}
    J::Int
    M::Int
    rows::Vector{UnitRange{Int}}
end

function PGPanel(prod::Vector{Int}, mkt::Vector{Int}, J::Int, M::Int)
    issorted(prod) || error("PGPanel: rows must be sorted by product.")
    rows = [searchsortedfirst(prod, j):searchsortedlast(prod, j) for j in 1:J]
    return PGPanel(prod, mkt, J, M, rows)
end

"""
    pg_subpanel(pn, keep_product) -> (row_mask, sub_panel)

Rows of the products with keep_product[j] == true, and the panel of those rows
with products re-indexed 1..J_sub in their original order.
"""
function pg_subpanel(pn::PGPanel, keep_product::AbstractVector{Bool})
    row_mask = keep_product[pn.prod]
    newidx = zeros(Int, pn.J)
    newidx[keep_product] = 1:count(keep_product)
    sub = PGPanel(newidx[pn.prod[row_mask]], pn.mkt[row_mask], count(keep_product), pn.M)
    return row_mask, sub
end

# ─────────────────────────────────────────────────────────────────────────────
# GFE least squares
# ─────────────────────────────────────────────────────────────────────────────

"""
    pg_fit(y, X, grow, G, pn) -> (gam, kap)

Least squares of y on group-specific slopes and group-market intercepts, given the
group `grow[i]` of each row. gam is G × P (a row of NaN for a group with P+1 rows
or fewer); kap is G × M (NaN where the group has no row in the market). Slopes come
from the regression within group-market cells (the intercepts are partialled out).
"""
function pg_fit(y::Vector{Float64}, X::Matrix{Float64}, grow::Vector{Int}, G::Int, pn::PGPanel)
    N, P = size(X)
    M = pn.M
    cnt = zeros(G * M)
    ym = zeros(G * M)
    Xm = zeros(G * M, P)
    idx = Vector{Int}(undef, N)
    @inbounds for i in 1:N
        c = (grow[i] - 1) * M + pn.mkt[i]
        idx[i] = c
        cnt[c] += 1.0
        ym[c] += y[i]
        for p in 1:P
            Xm[c, p] += X[i, p]
        end
    end
    @inbounds for c in 1:G*M
        if cnt[c] > 0
            ym[c] /= cnt[c]
            for p in 1:P
                Xm[c, p] /= cnt[c]
            end
        end
    end
    XtX = zeros(P, P, G)
    Xty = zeros(P, G)
    nrow_g = zeros(Int, G)
    xd = zeros(P)
    @inbounds for i in 1:N
        c = idx[i]
        g = grow[i]
        nrow_g[g] += 1
        yd = y[i] - ym[c]
        for p in 1:P
            xd[p] = X[i, p] - Xm[c, p]
        end
        for a in 1:P
            Xty[a, g] += xd[a] * yd
            for b in 1:P
                XtX[a, b, g] += xd[a] * xd[b]
            end
        end
    end
    gam = fill(NaN, G, P)
    for g in 1:G
        if nrow_g[g] > P + 1
            gam[g, :] = pinv(XtX[:, :, g]) * Xty[:, g]   # minimum-norm solution
        end
    end
    kap = fill(NaN, G, M)
    @inbounds for g in 1:G, m in 1:M
        c = (g - 1) * M + m
        if cnt[c] > 0 && !isnan(gam[g, 1])
            s = ym[c]
            for p in 1:P
                s -= Xm[c, p] * gam[g, p]
            end
            kap[g, m] = s
        end
    end
    return gam, kap
end

"""
    pg_costs(y, X, gam, kap, pn) -> C (J × G)

C[j, g] = sum over the rows of product j of the squared residual under group g;
Inf if group g has no slopes or no intercept in one of j's markets.
"""
function pg_costs(y::Vector{Float64}, X::Matrix{Float64}, gam::Matrix{Float64}, kap::Matrix{Float64}, pn::PGPanel)
    G = size(gam, 1)
    N, P = size(X)
    C = zeros(pn.J, G)
    bad = [any(isnan, view(gam, g, :)) for g in 1:G]
    @inbounds for i in 1:N
        j = pn.prod[i]
        m = pn.mkt[i]
        for g in 1:G
            if bad[g] || isnan(kap[g, m])
                C[j, g] = Inf
                continue
            end
            r = y[i] - kap[g, m]
            for p in 1:P
                r -= X[i, p] * gam[g, p]
            end
            C[j, g] += r * r
        end
    end
    return C
end

rowargmin(C::Matrix{Float64}) = [argmin(view(C, j, :)) for j in 1:size(C, 1)]

"""
    pg_run(y, X, G, pn, a0, rng; max_iter=100) -> (ssr, a, gam, kap)

Alternate the fit and the assignment step from the product-level assignment a0
until the assignment does not change (or max_iter). An empty group gets one
random product before each fit.
"""
function pg_run(y::Vector{Float64}, X::Matrix{Float64}, G::Int, pn::PGPanel, a0::Vector{Int},
                rng::AbstractRNG; max_iter::Int=100)
    a = copy(a0)
    J = pn.J
    for it in 1:max_iter
        for g in 1:G
            any(==(g), a) || (a[rand(rng, 1:J)] = g)
        end
        gam, kap = pg_fit(y, X, a[pn.prod], G, pn)
        a_new = rowargmin(pg_costs(y, X, gam, kap, pn))
        a_new == a && break
        a = a_new
    end
    gam, kap = pg_fit(y, X, a[pn.prod], G, pn)
    C = pg_costs(y, X, gam, kap, pn)
    ssr = sum(C[j, a[j]] for j in 1:J)
    return ssr, a, gam, kap
end

"""
    pg_nsim_rule(G, P, M; floor=2000) -> Int

Number of random starting partitions: max(G(P+M)·50, 2000) (Section 4.3.2). P is the
number of covariates of the stage, M the number of markets. 1 for G = 1.
"""
pg_nsim_rule(G::Int, P::Int, M::Int; floor::Int=2000) = G == 1 ? 1 : max(G * (P + M) * 50, floor)

"""
    pg_product_coefficients(y, X, pn) -> B (J × (1 + Pv))

Product-level least squares of y on an intercept and the covariates of X that vary
across the markets of a product, over the markets where the product is sold. Each
coefficient is standardised across products and clipped to [-5, 5], so that k-means
weighs the coefficients equally and a few noisy products do not take a cluster each.
"""
function pg_product_coefficients(y::Vector{Float64}, X::Matrix{Float64}, pn::PGPanel)
    P = size(X, 2)
    varies(c) = any(j -> length(pn.rows[j]) > 1 &&
                         maximum(view(X, pn.rows[j], c)) - minimum(view(X, pn.rows[j], c)) > 1e-10, 1:pn.J)
    cols = filter(varies, 1:P)
    B = zeros(pn.J, 1 + length(cols))
    for j in 1:pn.J
        r = pn.rows[j]
        isempty(r) && continue
        Xj = hcat(ones(length(r)), X[r, cols])
        B[j, :] = pinv(Xj) * y[r]          # minimum-norm solution if j has few markets
    end
    for c in 1:size(B, 2)
        sd = std(B[:, c])
        B[:, c] = sd > 0 ? clamp.((B[:, c] .- mean(B[:, c])) ./ sd, -5.0, 5.0) : zeros(pn.J)
    end
    return B
end

"""
    pg_kmeans_starts(B, G, n, seed, M) -> Vector of n product-level assignments

Starting partitions from k-means with G clusters on the product coefficients B
(`pg_product_coefficients`), Section 4.3.2: the first on B, the others on B plus
normal noise with standard deviation 1/sqrt(M) (in standardised units).
"""
function pg_kmeans_starts(B::Matrix{Float64}, G::Int, n::Int, seed::Int, M::Int)
    (n <= 0 || G == 1) && return Vector{Int}[]
    starts = Vector{Vector{Int}}(undef, n)
    for s in 1:n
        rng = Xoshiro(seed + s)
        Bs = s == 1 ? B : B .+ randn(rng, size(B)) ./ sqrt(M)
        km = kmeans(Matrix(Bs'), G; maxiter=1000, display=:none, rng=rng)
        starts[s] = copy(km.assignments)
    end
    return starts
end

"""
    pg_multistart(y, X, G, pn, nstarts, seed; extra=Vector{Int}[]) -> NamedTuple

Best of `nstarts` random starts (start s draws its assignment from Xoshiro(seed + s))
and of the starting assignments in `extra` (the k-means starts), run in parallel over
threads. Returns the best SSR and assignment, the number of runs within 0.1% of the
best SSR (n_within), whether the best came from an extra start, and the best SSR
among the random starts and among the extra starts. G = 1 is a single regression.
"""
function pg_multistart(y::Vector{Float64}, X::Matrix{Float64}, G::Int, pn::PGPanel, nstarts::Int, seed::Int;
                       extra::Vector{Vector{Int}}=Vector{Int}[])
    if G == 1
        a1 = ones(Int, pn.J)
        gam1, kap1 = pg_fit(y, X, a1[pn.prod], 1, pn)
        ssr1 = sum(pg_costs(y, X, gam1, kap1, pn))
        return (ssr=ssr1, assign=a1, n_within=1, best_from_extra=false, ssr_random=ssr1, ssr_extra=NaN, n_runs=1)
    end
    n = nstarts + length(extra)
    ssrs = fill(Inf, n)
    assigns = Vector{Vector{Int}}(undef, n)
    Threads.@threads for s in 1:n
        rng_s = Xoshiro(seed + s)
        a0_s = s <= nstarts ? rand(rng_s, 1:G, pn.J) : copy(extra[s-nstarts])
        ssr_s, a_s, _, _ = pg_run(y, X, G, pn, a0_s, rng_s)
        # a run that ends (unconverged) with an empty group does not count
        ssrs[s] = length(unique(a_s)) == G ? ssr_s : Inf
        assigns[s] = a_s
    end
    isfinite(minimum(ssrs)) || error("pg_multistart: no start ended with $G non-empty groups and a finite SSR.")
    b = argmin(ssrs)
    best = ssrs[b]
    n_within = count(<(best * 1.001), ssrs)
    ssr_random = nstarts > 0 ? minimum(ssrs[1:nstarts]) : Inf
    ssr_extra = isempty(extra) ? NaN : minimum(ssrs[nstarts+1:end])
    return (ssr=best, assign=assigns[b], n_within=n_within, best_from_extra=b > nstarts,
            ssr_random=ssr_random, ssr_extra=ssr_extra, n_runs=n)
end

"""
    pg_fitted(X, gam, kap, a, pn) -> Vector (one value per row)

Fitted values of the rows under the product-level assignment a. NaN where the
assigned group has no intercept in the row's market, or where a[j] == 0.
"""
function pg_fitted(X::Matrix{Float64}, gam::Matrix{Float64}, kap::Matrix{Float64}, a::Vector{Int}, pn::PGPanel)
    N, P = size(X)
    out = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        g = a[pn.prod[i]]
        if g == 0
            out[i] = NaN
            continue
        end
        s = kap[g, pn.mkt[i]]
        for p in 1:P
            s += X[i, p] * gam[g, p]
        end
        out[i] = s
    end
    return out
end

"""
    pg_holdout(y, X, gam, kap, hp) -> NamedTuple

Assign each held-out product to the group whose fitted line (training slopes and
intercepts) gives the smallest sum of squared residuals over the markets where it
is sold, and score it with those residuals. A group is a candidate only if it has
an intercept in every market of the product; if no group covers all of them, the
candidates are the groups covering the most markets and only the covered rows are
scored (n_fallback, n_dropped count these cases). Rows of X with NaN must be
removed before the call.
"""
function pg_holdout(y::Vector{Float64}, X::Matrix{Float64}, gam::Matrix{Float64}, kap::Matrix{Float64}, hp::PGPanel)
    G, P = size(gam)
    bad = [any(isnan, view(gam, g, :)) for g in 1:G]
    labels = zeros(Int, hp.J)
    sse = zeros(hp.J)
    nobs = zeros(Int, hp.J)
    n_fallback, n_dropped = 0, 0
    for j in 1:hp.J
        r = hp.rows[j]
        isempty(r) && continue
        cover = [bad[g] ? -1 : count(i -> !isnan(kap[g, hp.mkt[i]]), r) for g in 1:G]
        full = findall(==(length(r)), cover)
        if isempty(full)
            n_fallback += 1
            if maximum(cover) <= 0
                n_dropped += length(r)
                continue
            end
            cands = findall(==(maximum(cover)), cover)
        else
            cands = full
        end
        best_g, best_s, best_n = 0, Inf, 0
        for g in cands
            s, n = 0.0, 0
            @inbounds for i in r
                k = kap[g, hp.mkt[i]]
                isnan(k) && continue
                e = y[i] - k
                for p in 1:P
                    e -= X[i, p] * gam[g, p]
                end
                s += e * e
                n += 1
            end
            if s < best_s
                best_g, best_s, best_n = g, s, n
            end
        end
        labels[j], sse[j], nobs[j] = best_g, best_s, best_n
        n_dropped += length(r) - best_n
    end
    return (labels=labels, sse=sse, nobs=nobs, n_fallback=n_fallback, n_dropped=n_dropped)
end

"""
    pg_best_matching(C) -> (perm, score)

Best one-to-one matching of the labels of rows to the labels of columns of a K × K
contingency table: perm[a] = matched column label. Exhaustive search (K ≤ 10).
"""
function pg_best_matching(C::AbstractMatrix{<:Integer})
    K = size(C, 1)
    best_score, best_perm = -1, collect(1:K)
    perm = zeros(Int, K)
    used = falses(K)
    function rec(i, score)
        if i > K
            if score > best_score
                best_score = score
                best_perm = copy(perm)
            end
            return
        end
        for c in 1:K
            used[c] && continue
            used[c] = true
            perm[i] = c
            rec(i + 1, score + C[i, c])
            used[c] = false
        end
    end
    rec(1, 0)
    return best_perm, best_score
end

"""
    align_labels(a, ref, K) -> (a_aligned, agreement)

Relabel the assignment a (labels 1..K) to agree as much as possible with the
reference assignment ref (labels 1..K), so that nest numbers keep their meaning
(e.g. nest 2 = Light Beer at K = 4 in the paper). Renaming only: the partition is
unchanged. agreement = share of products with the same label.
"""
function align_labels(a::Vector{Int}, ref::Vector{Int}, K::Int)
    C = zeros(Int, K, K)
    for j in eachindex(a)
        C[a[j], ref[j]] += 1
    end
    perm, score = pg_best_matching(C)
    return perm[a], score / length(a)
end

"""
    pg_order_by_price(a, p, pn, G) -> a_sorted

Relabel price groups 1..G in increasing order of the mean observed log price of
their rows (deterministic labels for the price stage).
"""
function pg_order_by_price(a::Vector{Int}, p::Vector{Float64}, pn::PGPanel, G::Int)
    grow = a[pn.prod]
    means = [any(==(g), grow) ? mean(p[grow.==g]) : Inf for g in 1:G]
    order = sortperm(means)
    newlab = zeros(Int, G)
    newlab[order] = 1:G
    return newlab[a]
end

# ─────────────────────────────────────────────────────────────────────────────
# Data for the two stages
# ─────────────────────────────────────────────────────────────────────────────

"""
    pg_data(data::DDNLData) -> NamedTuple

Rows of `data` with the product sold in the market (Y ≠ 0), in the panel's
product-then-market order, and the covariates of the two stages:
x = data.X (demand stage, besides p̂) and W = (data.X, data.Z) (price stage).
`present` marks those rows in the full J·M panel.
"""
function pg_data(data::DDNLData)
    present = data.Y .!= 0
    prod = data.product_id[present]
    mkt = data.market_id[present]
    issorted(collect(zip(data.product_id, data.market_id))) ||
        error("DDNLData rows must be sorted by product, then market.")
    pn = PGPanel(Vector{Int}(prod), Vector{Int}(mkt), data.J, data.M)
    x = Matrix{Float64}(data.X[present, :])
    W = Matrix{Float64}(hcat(x, data.Z[present, :]))
    return (pn=pn, present=present, p=Vector{Float64}(data.prices[present]),
            y=Vector{Float64}(data.Y[present]), x=x, W=W)
end

_nsim(G, P, M, opts) = G == 1 ? 1 : (opts.pg_nsim > 0 ? opts.pg_nsim : pg_nsim_rule(G, P, M; floor=opts.n_starts))
_nkmeans(opts) = opts.n_kmeans < 0 ? 100 : opts.n_kmeans

# ─────────────────────────────────────────────────────────────────────────────
# Full-sample classifier (3_group_classifier_pricegroups.jl)
# ─────────────────────────────────────────────────────────────────────────────

"""
    price_stage(data, G, opts) -> PriceStageResult

Price stage of the two-stage classifier on all products: GFE of log price on
group-specific slopes on w = (X, Z) and price-group × market intercepts, G price
groups; best of max(G(P+M)·50, n_starts) random starts (seed 100000·G) and n_kmeans
k-means starts (seed 900000000 + 100000·G). Price groups are ordered by mean log price.
p̂ (`p_hat`, length J·M, NaN where the product is not sold) are the fitted values.
"""
function price_stage(data::DDNLData, G::Int, opts::DDNLOptions; D=pg_data(data))
    pn, p, W = D.pn, D.p, D.W
    nk = _nkmeans(opts)
    km = pg_kmeans_starts(pg_product_coefficients(p, W, pn), G, nk, 900_000_000 + 100_000 * G, pn.M)
    r = pg_multistart(p, W, G, pn, _nsim(G, size(W, 2), pn.M, opts), 100_000 * G; extra=km)
    a = pg_order_by_price(r.assign, p, pn, G)
    gam, kap = pg_fit(p, W, a[pn.prod], G, pn)
    ph = pg_fitted(W, gam, kap, a, pn)
    any(isnan, ph) && error("p_hat has missing values (a price group without an intercept in a market of its products).")
    p_hat = fill(NaN, length(data.Y))
    p_hat[D.present] = ph
    r2 = 1 - sum(abs2, p .- ph) / sum(abs2, p .- mean(p))
    opts.verbose && @printf("  Price stage, G = %d: SSR = %.4f (%d of %d runs within 0.1%%), R² of log price on p̂ = %.4f\n",
                            G, r.ssr, r.n_within, r.n_runs, r2)
    return PriceStageResult(G, a, gam, kap, r.ssr, p_hat, r2, r.n_within, r.n_runs)
end

"""
    demand_stage(data, price::PriceStageResult, K, opts; reference=nothing) -> ClassificationResult

Demand stage on all products: GFE of y = log s_j − log s_0 on nest-specific slopes on
(p̂, X) and nest × market intercepts, K nests; best of max(K(P+M)·50, n_starts) random
starts (seed 5000000 + 100000·K) and n_kmeans k-means starts (seed 950000000 + 100000·K).
If `reference` (labels 1..K per product) is given, nest labels are renamed to match it
(`align_labels`); the partition does not change. `parameters` holds vec(β) (K × P slopes).
"""
function demand_stage(data::DDNLData, price::PriceStageResult, K::Int, opts::DDNLOptions;
                      reference::Union{Nothing,Vector{Int}}=nothing, D=pg_data(data))
    pn = D.pn
    X = Matrix{Float64}(hcat(price.p_hat[D.present], D.x))
    if K == 1
        r = pg_multistart(D.y, X, 1, pn, 1, 0)
    else
        km = pg_kmeans_starts(pg_product_coefficients(D.y, X, pn), K, _nkmeans(opts), 950_000_000 + 100_000 * K, pn.M)
        r = pg_multistart(D.y, X, K, pn, _nsim(K, size(X, 2), pn.M, opts), 5_000_000 + 100_000 * K; extra=km)
    end
    a = r.assign
    agree = NaN
    if reference !== nothing && K > 1
        a, agree = align_labels(a, reference, K)
    end
    gam, _ = pg_fit(D.y, X, a[pn.prod], K, pn)
    opts.verbose && @printf("  Demand stage, K = %d: SSR = %.2f (%d of %d runs within 0.1%%)%s\n", K, r.ssr, r.n_within,
                            r.n_runs, isnan(agree) ? "" : @sprintf(", agreement with reference labels %.3f", agree))
    return ClassificationResult(K, labels_to_indicator(a, K), a, vec(gam), r.ssr, true, r.n_runs)
end

"""
    classify_pricegroups(data, opts; G, K_range=opts.K_range, references=Dict()) -> (price, classifications)

Full-sample two-stage classifier: the price stage at G, then the demand stage for
every K in K_range (K = 1 is a single regression). `references[K]` (optional) gives
reference labels for the nests at K.
"""
function classify_pricegroups(data::DDNLData, opts::DDNLOptions; G::Int,
                              K_range=opts.K_range, references::AbstractDict=Dict{Int,Vector{Int}}())
    D = pg_data(data)
    price = price_stage(data, G, opts; D=D)
    cls = ClassificationResult[]
    for K in K_range
        push!(cls, demand_stage(data, price, K, opts; reference=get(references, K, nothing), D=D))
    end
    return price, cls
end

# ─────────────────────────────────────────────────────────────────────────────
# Product-fold cross-validation (4f_cv_pricegroups.jl)
# ─────────────────────────────────────────────────────────────────────────────

"""
    cv_folds(J; n_folds=10, seed=20261110, product_keys=1:J) -> Vector{Int}

Fold of each product: shuffle the sorted product keys with Xoshiro(seed) and deal
them to folds 1..n_folds in turn (the rule of the replication pipeline). Pass the
original product identifiers as `product_keys` (sorted) to reproduce the paper's folds.
"""
function cv_folds(J::Int; n_folds::Int=10, seed::Int=20261110, product_keys=1:J)
    keys = collect(product_keys)
    length(keys) == J || error("product_keys must have J entries.")
    perm = shuffle(Xoshiro(seed), copy(keys))
    fold_of = Dict(q => mod(i - 1, n_folds) + 1 for (i, q) in enumerate(perm))
    return [fold_of[q] for q in keys]
end

"""
    cv_price(data, folds, G_range, opts) -> NamedTuple (results, heldout_groups)

Price stage out of sample. For each fold f and G: the price stage on the training
products (random seed 1e9 + 1e7·f + 1e5·G, k-means seed 3e9 + 1e7·f + 1e5·G); each
held-out product goes to the price group whose fitted line gives the smallest sum of
squared residuals of its log price, and is scored with those residuals.
MSE_f(G) = held-out SSR / held-out observations. `heldout_groups[(f, G)]` keeps the
price group of every product (training and held-out), needed by `cv_demand`.
"""
function cv_price(data::DDNLData, folds::Vector{Int}, G_range, opts::DDNLOptions; D=pg_data(data),
                  only_folds=nothing)
    res = DataFrame(fold=Int[], G=Int[], mse=Float64[], sse=Float64[], n_heldout_obs=Int[],
                    n_fallback_products=Int[], n_dropped_obs=Int[], train_ssr=Float64[], n_within=Int[])
    groups = Dict{Tuple{Int,Int},Vector{Int}}()
    nk = _nkmeans(opts)
    for f in (only_folds === nothing ? sort(unique(folds)) : only_folds), G in G_range
        tr = folds .!= f
        rows_tr, sp_tr = pg_subpanel(D.pn, tr)
        rows_ho, sp_ho = pg_subpanel(D.pn, .!tr)
        ptr, Wtr = D.p[rows_tr], D.W[rows_tr, :]
        km = pg_kmeans_starts(pg_product_coefficients(ptr, Wtr, sp_tr), G, nk,
                              3_000_000_000 + 10_000_000 * f + 100_000 * G, D.pn.M)
        r = pg_multistart(ptr, Wtr, G, sp_tr, _nsim(G, size(D.W, 2), D.pn.M, opts),
                          1_000_000_000 + 10_000_000 * f + 100_000 * G; extra=km)
        gam, kap = pg_fit(ptr, Wtr, r.assign[sp_tr.prod], G, sp_tr)
        h = pg_holdout(D.p[rows_ho], D.W[rows_ho, :], gam, kap, sp_ho)
        n_obs = sum(h.nobs)
        push!(res, (f, G, sum(h.sse) / n_obs, sum(h.sse), n_obs, h.n_fallback, h.n_dropped, r.ssr, r.n_within))
        a = zeros(Int, data.J)
        a[tr] = r.assign
        a[.!tr] = h.labels
        groups[(f, G)] = a
        opts.verbose && @printf("  CV price  fold %2d G=%d: held-out MSE %.5f\n", f, G, sum(h.sse) / n_obs)
    end
    return (results=res, heldout_groups=groups)
end

"""
    cv_demand(data, folds, G, price_groups, K_range, opts) -> DataFrame

Demand stage out of sample, given the fold price stages at G (`price_groups[(f, G)]`
from `cv_price`). For each fold f and K: p̂ of the fold from the training price stage;
nests on the training products (random seed 2e9 + 1e7·f + 1e5·K, k-means seed
3e9 + 1e7·f + 1e5·(50+K)); each held-out product goes to the closest fitted line and
is scored with its residuals. Rows without p̂ are dropped.
`only_folds` (here and in `cv_price`) runs a subset of the folds, e.g. one per job.
"""
function cv_demand(data::DDNLData, folds::Vector{Int}, G::Int, price_groups::AbstractDict, K_range,
                   opts::DDNLOptions; D=pg_data(data), only_folds=nothing)
    res = DataFrame(fold=Int[], K=Int[], G_price=Int[], mse=Float64[], sse=Float64[], n_heldout_obs=Int[],
                    n_fallback_products=Int[], n_dropped_obs=Int[], train_ssr=Float64[], n_within=Int[])
    nk = _nkmeans(opts)
    for f in (only_folds === nothing ? sort(unique(folds)) : only_folds), K in K_range
        tr = folds .!= f
        rows_tr, sp_tr = pg_subpanel(D.pn, tr)
        rows_ho, sp_ho = pg_subpanel(D.pn, .!tr)
        lab = price_groups[(f, G)]
        a_tr, a_ho = lab[tr], lab[.!tr]
        gam_p, kap_p = pg_fit(D.p[rows_tr], D.W[rows_tr, :], a_tr[sp_tr.prod], G, sp_tr)
        ph_tr = pg_fitted(D.W[rows_tr, :], gam_p, kap_p, a_tr, sp_tr)
        ph_ho = pg_fitted(D.W[rows_ho, :], gam_p, kap_p, a_ho, sp_ho)
        any(isnan, ph_tr) && error("Training p_hat has missing values (fold $f).")
        ytr = D.y[rows_tr]
        Xtr = hcat(ph_tr, D.x[rows_tr, :])
        km = pg_kmeans_starts(pg_product_coefficients(ytr, Xtr, sp_tr), K, nk,
                              3_000_000_000 + 10_000_000 * f + 100_000 * (50 + K), D.pn.M)
        r = pg_multistart(ytr, Xtr, K, sp_tr, _nsim(K, size(Xtr, 2), D.pn.M, opts),
                          2_000_000_000 + 10_000_000 * f + 100_000 * K; extra=km)
        gam, kap = pg_fit(ytr, Xtr, r.assign[sp_tr.prod], K, sp_tr)
        ok = .!isnan.(ph_ho)
        hp = PGPanel(sp_ho.prod[ok], sp_ho.mkt[ok], sp_ho.J, D.pn.M)
        h = pg_holdout(D.y[rows_ho][ok], hcat(ph_ho, D.x[rows_ho, :])[ok, :], gam, kap, hp)
        n_obs = sum(h.nobs)
        push!(res, (f, K, G, sum(h.sse) / n_obs, sum(h.sse), n_obs, h.n_fallback,
                    h.n_dropped + count(!, ok), r.ssr, r.n_within))
        opts.verbose && @printf("  CV demand fold %2d K=%d (G=%d): held-out MSE %.5f\n", f, K, G, sum(h.sse) / n_obs)
    end
    return res
end

"""
    cv_curve(results, key) -> DataFrame (key, cv_mse, cv_ssr)

CV-MSE (mean of the fold MSEs) and held-out SSR (sum over folds) by value of `key`
(:G or :K), for the values with every fold done.
"""
function cv_curve(results::DataFrame, key::Symbol)
    nf = length(unique(results.fold))
    vals = sort(unique(results[!, key]))
    vals = filter(v -> count(==(v), results[!, key]) == nf, vals)
    return DataFrame(key => vals,
                     :cv_mse => [mean(results.mse[results[!, key].==v]) for v in vals],
                     :cv_ssr => [sum(results.sse[results[!, key].==v]) for v in vals])
end

"""
    elbow_candidates(k_vals, v) -> (k_chord, k_pct, distances)

The two elbow candidates of the paper on a curve v(k): maximum distance to the chord
on normalised axes, and the largest fall in the percentage drop (`find_elbow_chord`,
`find_elbow_secondderiv`).
"""
function elbow_candidates(k_vals::Vector{Int}, v::Vector{Float64})
    k_chord, dist = find_elbow_chord(k_vals, v)
    k_pct, _, _ = find_elbow_secondderiv(k_vals, v)
    return k_chord, k_pct, dist
end

"Diagnostic only, recorded as in the pipeline (`G_second_diff_paper` of cv_g_selection_pricegroups.csv): argmax of the plain second difference v(k+1) − 2v(k) + v(k−1). Not part of the rule; the paper's criterion is the percentage-drop elbow (`find_elbow_secondderiv`)."
second_difference_elbow(kv, v) = kv[argmax([v[i+1] - 2v[i] + v[i-1] for i in 2:length(v)-1])+1]

"Values ≥ 2, contiguous: the grid the elbow uses."
function _elbow_grid(curve::DataFrame, key::Symbol)
    c = curve[curve[!, key].>=2, :]
    nrow(c) >= 3 || error("Need at least three values of $key ≥ 2 with every fold done (have $(nrow(c))).")
    kv = Vector{Int}(c[!, key])
    kv == collect(first(kv):last(kv)) || error("Values of $key are not contiguous: $kv")
    return kv, Float64.(c.cv_mse)
end

"""
    select_g(cv_price_results) -> NamedTuple (G_star, G_chord, G_pct, curve)

G* = the larger of the chord and percentage-drop elbows of CV-MSE(G), G ≥ 2 (the rule
for K without the σ check: the price stage has no σ).
"""
function select_g(results::DataFrame)
    curve = cv_curve(results, :G)
    gv, mse = _elbow_grid(curve, :G)
    g_chord, g_pct, _ = elbow_candidates(gv, mse)
    return (G_star=max(g_chord, g_pct), G_chord=g_chord, G_pct=g_pct,
            G_second_diff_paper=second_difference_elbow(gv, mse), curve=curve)
end

"""
    select_k_rule(k_vals, v, sigma_ok) -> ElbowResult

K* by the rule of Section 4.3.1: candidates = chord and percentage-drop elbows of the
curve v(k); a candidate is dropped if `sigma_ok(k)` is false (the full-sample IV σ at
that K is outside (0, 1)); K* = the largest remaining candidate (the chord elbow if
none remains).
"""
function select_k_rule(k_vals::Vector{Int}, v::Vector{Float64}, sigma_ok::Function)
    k_chord, k_pct, dist = elbow_candidates(k_vals, v)
    kept = filter(sigma_ok, unique([k_chord, k_pct]))
    k_star = isempty(kept) ? k_chord : maximum(kept)
    return ElbowResult(k_chord, k_pct, k_star, v, k_vals, dist)
end

"""
    select_k_cv(cv_demand_results, data, classifications, opts) -> ElbowResult

K* from the CV-MSE of the demand stage (K ≥ 2): `select_k_rule` with the σ check run
on the full-sample second step at each candidate K (`classifications` from
`classify_pricegroups`).
"""
function select_k_cv(results::DataFrame, data::DDNLData, classifications::Vector{ClassificationResult},
                     opts::DDNLOptions)
    curve = cv_curve(results, :K)
    kv, mse = _elbow_grid(curve, :K)
    return select_k_rule(kv, mse, k -> _sigma_ok(k, data, classifications, opts))
end

function _sigma_ok(k, data, classifications, opts)
    i = findfirst(c -> c.k == k, classifications)
    i === nothing && return true          # no full-sample classification at k: no check, as the pipeline
    cr = classifications[i]
    try
        est = second_step_estimate(data, cr.groups, cr.k, opts)
        return all(0 .< est.sigma .< 1)
    catch e
        opts.verbose && println("    σ check failed for K=$k: $e")
        return false
    end
end

# ============================================================================
# validate_pricegroups.jl — The paper's baseline with the package, step by step
# Developed by Milena Almagro and Juan Felipe Herrera.
# ============================================================================
#
# Reproduces the paper's baseline procedure (two-stage classifier with price
# groups, Section 4) and compares every step with the replication pipeline's files:
#
#   1. Price stage at G = 4 (all starts of the paper's rule)
#        vs price_groups_pricegroups.csv, p_hat_pricegroups.csv, max_iter_done_pricegroups.csv
#   2. Demand stage at K = 1..10, labels renamed to the pipeline's nest-label reference
#        (crosswalks/nest_label_reference.csv of the replication repository)
#        vs classification_results_pricegroups.csv, max_iter_done_pricegroups.csv
#   3. G* and K* from the pipeline's cross-validation results (cv_oos_products_pricegroups/)
#        vs cv_g_selection_pricegroups.csv, cv_k_selection_products_pricegroups.csv
#   4. Second step and elasticities at K* (estimation_results_k4_pricegroups.tex)
#   5. (optional, VALIDATE_CV_FOLD=f) cross-validation of fold f at G = 4 and K = 4
#        vs price_result_fold<f>_g4.csv and result_fold<f>_k4.csv
#
# Steps 1-2 take about 30 minutes with 16 threads, about 2 hours with 7 (150,000 GFE runs);
# step 5 about 10 more minutes.
#
# TO RUN (from the ddnests folder):
#   julia --project=. -t 7 examples/validate_pricegroups.jl
# Environment: DDNL_DATA_DIR (default ~/Dropbox/data_driven_nests_data/Nielsen/data_replication),
#   VALIDATE_CV_FOLD (default 0 = skip step 5), VALIDATE_MAX_K (default 10),
#   DDNL_LABEL_REF (nest-label reference; default crosswalks/nest_label_reference.csv of the
#   replication repository, see LABEL_REF below).
# ============================================================================

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using ddnests
using DataFrames, CSV, Statistics, LinearAlgebra, Printf

const DATA_DIR = get(ENV, "DDNL_DATA_DIR",
    joinpath(homedir(), "Dropbox", "data_driven_nests_data", "Nielsen", "data_replication"))
const CV_DIR = joinpath(DATA_DIR, "cv_oos_products_pricegroups")
const CV_FOLD = parse(Int, get(ENV, "VALIDATE_CV_FOLD", "0"))
const MAX_K = parse(Int, get(ENV, "VALIDATE_MAX_K", "10"))
dpath(f) = joinpath(DATA_DIR, f)
# Nest-label reference: the pipeline (2b_classifier_pricegroups.jl) renames the baseline nests
# to crosswalks/nest_label_reference.csv of the replication repository (since 2026-12-13;
# at K = 4: 1 Regular/Lager, 2 Light Beer, 3 Special/Craft, 4 Boutique Craft). Renaming only:
# the partitions do not depend on it. Looked up in DDNL_LABEL_REF, then in the repository that
# contains this package (Package/DataDrivenNests), then in DDNL_REPLICATION_DIR.
function label_ref_path()
    haskey(ENV, "DDNL_LABEL_REF") && return ENV["DDNL_LABEL_REF"]
    cands = [joinpath(@__DIR__, "..", "..", "..", "crosswalks", "nest_label_reference.csv")]
    haskey(ENV, "DDNL_REPLICATION_DIR") &&
        push!(cands, joinpath(ENV["DDNL_REPLICATION_DIR"], "crosswalks", "nest_label_reference.csv"))
    i = findfirst(isfile, cands)
    i === nothing && error("Nest-label reference not found. Set DDNL_LABEL_REF to " *
        "crosswalks/nest_label_reference.csv of the replication repository, or DDNL_REPLICATION_DIR to that repository.")
    return cands[i]
end
const LABEL_REF = label_ref_path()

checks = Tuple{String,Bool,String}[]
check(name, ok, detail="") = (push!(checks, (name, ok, detail)); println(ok ? "  ✓ " : "  ✗ ", name, isempty(detail) ? "" : "  ($detail)"))

println("="^70)
println("Paper baseline (price groups) with ddnests.jl   threads: $(Threads.nthreads())")
println("Data: $DATA_DIR")
println("="^70)

# --------------------------------------------------------------------------
# Data (same columns as the pipeline: x = log unit size, log UPC quantity;
# price instruments = competing-brand Gandhi-Houde instruments)
# --------------------------------------------------------------------------
df = sort(DataFrame(CSV.File(dpath("panel_beer_structural_estimation.csv"))), [:product, :market])
products = sort(unique(df.product))
markets = sort(unique(df.market))
J, M = length(products), length(markets)
products == collect(1:J) && markets == collect(1:M) || error("Expected products 1..J and markets 1..M.")
shares = zeros(J, M)
for r in eachrow(df)
    shares[r.product, r.market] = r.market_share
end
data = DDNLData(Vector{Float64}(df.y),
                Matrix{Float64}(hcat(df.log_unit_size, df.log_upc_quantity)),
                Vector{Float64}(df.log_price), shares,
                Vector{Int}(df.product), Vector{Int}(df.market),
                Matrix{Float64}(hcat(df.gh_iv_upc_quantity, df.gh_iv_unit_size)),
                J, M, 2)
opts = DDNLOptions(verbose=true)
println("J = $J, M = $M, product-market observations = $(count(!=(0), data.Y))")

mid = DataFrame(CSV.File(dpath("max_iter_done_pricegroups.csv")))
cls_paper = sort(DataFrame(CSV.File(dpath("classification_results_pricegroups.csv"))), :product)
ref = sort(DataFrame(CSV.File(LABEL_REF)), :product)
println("Nest-label reference: ", normpath(LABEL_REF))

# --------------------------------------------------------------------------
# 1. Price stage
# --------------------------------------------------------------------------
println("\n[1] Price stage, G = 4")
t = time()
price = price_stage(data, 4, opts)
@printf("  %.0f s\n", time() - t)
pg_paper = sort(DataFrame(CSV.File(dpath("price_groups_pricegroups.csv"))), :product)
check("price groups = price_groups_pricegroups.csv (price_group_g4)", price.groups == pg_paper.price_group_g4,
      "$(count(price.groups .!= pg_paper.price_group_g4)) products differ")
check("price-stage SSR = max_iter_done_pricegroups.csv", isapprox(price.ssr, mid.price_ssr[1]; rtol=1e-9),
      @sprintf("%.6f vs %.6f", price.ssr, mid.price_ssr[1]))
ph_paper = DataFrame(CSV.File(dpath("p_hat_pricegroups.csv")))
ph_pkg = Dict(zip(zip(df.product, df.market), price.p_hat))
dmax = maximum(abs(ph_pkg[(r.product, r.market)] - r.p_hat) for r in eachrow(ph_paper))
check("p̂ = p_hat_pricegroups.csv", dmax < 1e-8, @sprintf("max abs difference %.1e", dmax))

# --------------------------------------------------------------------------
# 2. Demand stage
# --------------------------------------------------------------------------
println("\n[2] Demand stage, K = 1..$MAX_K (labels renamed to the nest-label reference)")
refs = Dict(K => Vector{Int}(ref[!, Symbol("group_k$K")]) for K in 2:MAX_K if hasproperty(ref, Symbol("group_k$K")))
t = time()
_, cls = classify_pricegroups(data, opts; G=4, K_range=1:MAX_K, references=refs)
@printf("  %.0f s\n", time() - t)
for c in cls
    c.k == 1 && continue
    paper = Vector{Int}(cls_paper[!, Symbol("group_k$(c.k)")])
    check("K = $(c.k): nests = classification_results_pricegroups.csv", c.group_labels == paper,
          "$(count(c.group_labels .!= paper)) products differ")
    check("K = $(c.k): SSR = max_iter_done_pricegroups.csv", isapprox(c.ssr, mid.SSR[c.k-1]; rtol=1e-9),
          @sprintf("%.4f vs %.4f", c.ssr, mid.SSR[c.k-1]))
end

# --------------------------------------------------------------------------
# 3. G* and K* from the pipeline's cross-validation results
# --------------------------------------------------------------------------
println("\n[3] Selection of G and K from the pipeline's fold results ($CV_DIR)")
stack_files(rx) = vcat([DataFrame(CSV.File(joinpath(CV_DIR, f))) for f in readdir(CV_DIR) if occursin(rx, f)]...; cols=:union)
cvp = stack_files(r"^price_result_fold\d+_g\d+\.csv$")
gs = select_g(select(cvp, :fold, :G, :mse, :sse))
g_paper = DataFrame(CSV.File(dpath("cv_g_selection_pricegroups.csv")))
check("G* = cv_g_selection_pricegroups.csv", gs.G_star == g_paper.G_star[1], "package $(gs.G_star), paper $(g_paper.G_star[1])")
cvd = stack_files(r"^result_fold\d+_k\d+\.csv$")
cvd = cvd[cvd.G_price.==gs.G_star, :]
# σ check on the paper's full-sample classifications (K = 2..8)
cls_full = [ClassificationResult(K, labels_to_indicator(Vector{Int}(cls_paper[!, Symbol("group_k$K")]), K),
                                 Vector{Int}(cls_paper[!, Symbol("group_k$K")]), Float64[], NaN, true, 0) for K in 2:8]
el = select_k_cv(select(cvd, :fold, :K, :mse, :sse), data, cls_full, opts)
k_paper = DataFrame(CSV.File(dpath("cv_k_selection_products_pricegroups.csv")))[1, :]
check("K chord / pct-drop elbows = cv_k_selection_products_pricegroups.csv",
      el.k_chord == k_paper.k_chord && el.k_secondderiv == k_paper.k_second_diff,
      "package $(el.k_chord)/$(el.k_secondderiv), paper $(k_paper.k_chord)/$(k_paper.k_second_diff)")
check("K* = cv_k_selection_products_pricegroups.csv", el.k_star == k_paper.k_star, "package $(el.k_star), paper $(k_paper.k_star)")

# --------------------------------------------------------------------------
# 4. Second step and elasticities at K*
# --------------------------------------------------------------------------
println("\n[4] Second step at K = $(el.k_star) (paper: estimation_results_k4_pricegroups.tex)")
c4 = cls[findfirst(c -> c.k == el.k_star, cls)]
est = second_step_estimate(data, c4.groups, el.k_star, opts)
ip = findfirst(==("price"), est.coef_names)
β = est.beta_IV[ip]
@printf("  log price IV: %.3f (%.3f)   σ: %s\n", β, est.se_IV[ip], join([@sprintf("%.3f", s) for s in est.sigma], ", "))
check("IV log price = -0.643 (0.046)", round(β, digits=3) == -0.643 && round(est.se_IV[ip], digits=3) == 0.046)
check("IV σ = 0.614, 0.906, 0.423, 0.130", round.(est.sigma, digits=3) == [0.614, 0.906, 0.423, 0.130])
s = aggregate_elasticities(elasticity_summary(data.shares, c4.groups, β, est.sigma, J, M))
@printf("  own-price elasticity: median %.3f, mean %.3f (%.3f); within-nest cross %.3f (%.3f)\n",
        s.own_median, s.own_mean, s.own_sd, s.within_mean, s.within_sd)
check("elasticities = -1.518; -2.240 (1.645); within 0.004 (0.019)",
      round.([s.own_median, s.own_mean, s.own_sd, s.within_mean, s.within_sd], digits=3) == [-1.518, -2.240, 1.645, 0.004, 0.019])

# --------------------------------------------------------------------------
# 5. One fold of the cross-validation (optional)
# --------------------------------------------------------------------------
if CV_FOLD > 0
    println("\n[5] Cross-validation, fold $CV_FOLD, G = 4 and K = 4")
    fa = DataFrame(CSV.File(joinpath(CV_DIR, "fold_product_assignment.csv")))
    folds = cv_folds(J)
    check("folds = fold_product_assignment.csv (seed 20261110)", folds == Vector{Int}(sort(fa, :product).fold))
    rp = cv_price(data, folds, 4:4, opts; only_folds=[CV_FOLD])
    rpf = rp.results[rp.results.fold.==CV_FOLD, :]
    pr = DataFrame(CSV.File(joinpath(CV_DIR, "price_result_fold$(CV_FOLD)_g4.csv")))
    check("price fold $CV_FOLD: held-out MSE = price_result_fold$(CV_FOLD)_g4.csv", isapprox(rpf.mse[1], pr.mse[1]; rtol=1e-9),
          @sprintf("%.8f vs %.8f", rpf.mse[1], pr.mse[1]))
    rd = cv_demand(data, folds, 4, rp.heldout_groups, 4:4, opts; only_folds=[CV_FOLD])
    rdf = rd[rd.fold.==CV_FOLD, :]
    dr = DataFrame(CSV.File(joinpath(CV_DIR, "result_fold$(CV_FOLD)_k4.csv")))
    check("demand fold $CV_FOLD: held-out MSE = result_fold$(CV_FOLD)_k4.csv", isapprox(rdf.mse[1], dr.mse[1]; rtol=1e-9),
          @sprintf("%.8f vs %.8f", rdf.mse[1], dr.mse[1]))
end

println("\n" * "="^70)
n_ok = count(c -> c[2], checks)
println("$n_ok of $(length(checks)) checks passed")
for c in checks
    c[2] || println("  FAILED: ", c[1], "  ", c[3])
end
println("="^70)

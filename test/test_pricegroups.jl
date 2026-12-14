# ddnests.jl tests: two-stage classifier with price groups. Developed by Milena Almagro and Juan Felipe Herrera.
using ddnests: PGPanel, pg_fit, pg_costs, pg_holdout, pg_data, pg_nsim_rule

"Synthetic panel with 2 price groups and 2 nests (different slopes), every product sold in every market but a few."
function pg_synthetic(; J=60, M=12, seed=7)
    rng = Random.Xoshiro(seed)
    nest = [j <= J ÷ 2 ? 1 : 2 for j in 1:J]
    pgrp = [isodd(j) ? 1 : 2 for j in 1:J]
    size_j = randn(rng, J)
    Y = zeros(J * M); X = zeros(J * M, 1); p = zeros(J * M); Z = zeros(J * M, 1)
    shares = zeros(J, M); pid = zeros(Int, J * M); mid = zeros(Int, J * M)
    for j in 1:J, m in 1:M
        i = (j - 1) * M + m
        pid[i], mid[i] = j, m
        z = randn(rng)
        x = size_j[j] + 0.3 * randn(rng)
        price = (pgrp[j] == 1 ? 0.5 + 0.8z : 1.5 - 0.6z) + 0.2x + 0.05m + 0.02randn(rng)
        y = (nest[j] == 1 ? -1.0 * price + 0.5x : -3.0 * price - 0.5x) + 0.1m + 0.05randn(rng)
        sold = !(j % 17 == 0 && m == 3)
        X[i, 1], Z[i, 1], p[i] = x, z, price
        Y[i] = sold ? y : 0.0
        shares[j, m] = sold ? 0.5 / J : 0.0
    end
    return DDNLData(Y, X, p, shares, pid, mid, Z, J, M, 1), nest, pgrp
end

@testset "Price groups (two-stage classifier)" begin

    @testset "GFE fit recovers exact slopes and intercepts" begin
        J, M = 6, 4
        prod = repeat(1:J, inner=M); mkt = repeat(1:M, J)
        pn = PGPanel(prod, mkt, J, M)
        g = [1, 1, 1, 2, 2, 2]
        x = collect(1.0:J*M) .^ 0.5
        y = [(g[prod[i]] == 1 ? 2.0 : -1.0) * x[i] + 0.1 * mkt[i] * g[prod[i]] for i in eachindex(x)]
        gam, kap = pg_fit(y, reshape(x, :, 1), g[prod], 2, pn)
        @test gam[:, 1] ≈ [2.0, -1.0]
        @test kap[1, :] ≈ 0.1 .* (1:M)
        @test kap[2, :] ≈ 0.2 .* (1:M)
        C = pg_costs(y, reshape(x, :, 1), gam, kap, pn)
        @test all(C[j, g[j]] < 1e-20 for j in 1:J)
        h = pg_holdout(y, reshape(x, :, 1), gam, kap, pn)
        @test h.labels == g
        @test pg_nsim_rule(1, 3, 48) == 1
        @test pg_nsim_rule(4, 3, 48) == 10200
        @test pg_nsim_rule(2, 1, 5) == 2000
    end

    @testset "align_labels and cv_folds" begin
        a = [2, 2, 1, 1, 3]
        ref = [1, 1, 2, 2, 3]
        b, agree = align_labels(a, ref, 3)
        @test b == ref
        @test agree == 1.0
        f1 = cv_folds(100); f2 = cv_folds(100)
        @test f1 == f2
        @test sort(unique(f1)) == 1:10
        @test all(count(==(k), f1) == 10 for k in 1:10)
    end

    @testset "Stages recover the true groups" begin
        data, nest, pgrp = pg_synthetic()
        opts = DDNLOptions(n_starts=50, pg_nsim=50, n_kmeans=5, verbose=false)
        price = price_stage(data, 2, opts)
        @test price isa PriceStageResult
        @test price.groups == pgrp || price.groups == 3 .- pgrp
        @test all(isnan, price.p_hat[data.Y .== 0])
        @test !any(isnan, price.p_hat[data.Y .!= 0])
        c = demand_stage(data, price, 2, opts; reference=nest)
        @test c.group_labels == nest
        @test size(c.groups) == (data.J, 2)
    end

    @testset "ddnl: fixed G and K, in-sample K, cross-validation" begin
        data, nest, _ = pg_synthetic()
        small = (n_starts=30, pg_nsim=30, n_kmeans=3, verbose=false)
        r = ddnl(data; G=2, K=2, references=Dict(2 => nest), small...)
        @test r isa DDNLResult
        @test r.optimal_k == 2
        @test r.group_labels == nest
        @test r.price_stage.G == 2
        @test r.cv === nothing
        @test length(r.estimation.sigma) == 2

        r2 = ddnl(data; G=2, K_range=1:4, k_selection=:in_sample_elbow, small...)
        @test r2.optimal_k in 2:4
        @test length(r2.classifications) == 4

        r3 = ddnl(data; cv_folds=3, G_range=1:4, K_range=1:4, K_cv_range=1:4, small...)
        @test r3.cv !== nothing
        @test r3.price_stage.G == r3.cv.G_selection.G_star
        @test nrow(r3.cv.price) == 3 * 4
        @test nrow(r3.cv.demand) == 3 * 4
        @test r3.optimal_k in 2:4
        @test r3.elbow.k_values == [2, 3, 4]
    end
end

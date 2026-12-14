# Developed by Milena Almagro and Juan Felipe Herrera.
@testset "Elasticities" begin

    @testset "compute_elasticities" begin
        J, M, K = 4, 3, 2
        gi = [1 0; 1 0; 0 1; 0 1]
        shares = rand(J, M) .* 0.1  # small shares
        # Normalize so shares sum < 1 per market
        for m in 1:M
            shares[:, m] ./= (sum(shares[:, m]) + 0.5)
        end

        beta_price = -2.0
        sigma = [0.5, 0.7]

        elas = compute_elasticities(shares, gi, beta_price, sigma, J, M)
        @test size(elas) == (J, J)

        # Own-price elasticities should be negative (beta_price < 0, formula yields negative)
        for j in 1:J
            @test elas[j, j] < 0
        end

        # Cross-price elasticities should be positive (substitutes)
        for i in 1:J, j in 1:J
            i == j && continue
            @test elas[i, j] > 0
        end

        # Within-group cross elasticities should be larger than between-group
        # Products 1,2 in same group; products 3,4 in same group
        within_12 = elas[1, 2]
        between_13 = elas[1, 3]
        @test within_12 > between_13
    end

    @testset "elasticity_summary, elasticity_stats, aggregate_elasticities" begin
        J, M, K = 4, 3, 2
        gi = [1 0; 1 0; 0 1; 0 1]
        shares = rand(J, M) .* 0.1
        for m in 1:M
            shares[:, m] ./= (sum(shares[:, m]) + 0.5)
        end
        shares[4, 1] = 0.0   # product 4 not sold in market 1
        beta_price = -2.0
        sigma = [0.5, 0.7]

        s = elasticity_summary(shares, gi, beta_price, sigma, J, M)
        @test size(s.mat) == (J, J)
        @test s.mat == compute_elasticities(shares, gi, beta_price, sigma, J, M)
        # Product level: all J products are sold somewhere
        @test s.own_n == J
        @test s.own_prod == [s.mat[j, j] for j in 1:J]
        @test s.own_median < 0 && s.own_mean < 0 && s.own_sd >= 0
        # Pooled cells: product 4 is sold in M-1 markets, the others in M
        @test s.pooled_own_n == 3 * M + (M - 1)
        @test s.n_common[3, 4] == M - 1 && s.n_common[1, 2] == M
        # Pairs: 2 ordered pairs within each nest, 8 across
        @test s.block_n[1, 1] == 2 && s.block_n[2, 2] == 2 && s.block_n[1, 2] == 4
        @test s.within_n == sum(s.block_n[k, k] for k in 1:K)
        @test s.across_n == 8
        @test s.within_mean > s.across_mean
        @test s.pooled_within_mean > s.pooled_across_mean

        stats = elasticity_stats(s)
        @test nrow(stats) == K
        @test stats.n_products == [2, 2]
        @test :own_median in propertynames(stats)
        @test :own_mean in propertynames(stats)
        @test :within_cross in propertynames(stats)
        @test :across_cross in propertynames(stats)
        @test all(stats.own_mean .< 0)
        @test all(stats.within_cross .> stats.across_cross)

        agg = aggregate_elasticities(s)
        @test agg.own_mean == s.own_mean
        @test agg.own_median == s.own_median
        @test agg.within_mean > 0 && agg.across_mean > 0

        blk = block_elasticity_dataframe(s)
        @test nrow(blk) == K && ncol(blk) == K + 1
    end

    @testset "elasticity_dataframe" begin
        elas = randn(3, 3)
        df = elasticity_dataframe(elas)
        @test nrow(df) == 3
        @test ncol(df) == 4  # product + 3 elasticity columns
    end
end

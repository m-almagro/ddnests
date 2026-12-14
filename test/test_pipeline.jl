# Developed by Milena Almagro and Juan Felipe Herrera.
@testset "Pipeline (ddnl_from_df)" begin

    @testset "Synthetic data end-to-end" begin
        # Generate a small synthetic dataset with known group structure
        Random.seed!(2024)
        J = 8    # products
        M = 10   # markets
        K = 2    # true groups

        # True group assignments: first 4 products in group 1, last 4 in group 2
        true_groups = vcat(ones(Int, 4), 2 * ones(Int, 4))

        # True parameters
        sigma_true = [0.5, 0.7]
        beta_x = 1.0
        beta_p = -2.0

        # Build panel DataFrame
        rows = []
        for j in 1:J
            for m in 1:M
                g = true_groups[j]
                x = 0.5 * g + 0.3 * randn()  # characteristic differs by group
                z = randn()  # cost shifter (instrument)
                price = 1.0 + 0.5 * x + 0.3 * z + 0.1 * randn()
                log_price = log(price)

                # Generate shares from nested logit structure
                share = 0.05 + 0.02 * randn()
                share = clamp(share, 0.001, 0.15)

                # Compute within-nest share (simplified)
                log_share_ratio = beta_x * x + beta_p * log_price + randn() * 0.5

                push!(rows, (
                    product_id = j,
                    market_id = m,
                    log_price = log_price,
                    market_share = share,
                    log_size = x,
                    y = log_share_ratio
                ))
            end
        end
        df = DataFrame(rows)

        # Build instruments first
        Z_mat = gandhi_houde_iv(df, [:log_size], :market_id, :product_id)
        df.gh_iv1 = Z_mat[:, 1]

        # Run pipeline with minimal settings for speed
        result = ddnl_from_df(df;
            y_col = :y,
            price_col = :log_price,
            product_col = :product_id,
            market_col = :market_id,
            share_col = :market_share,
            x_cols = [:log_size],
            Z_cols = [:gh_iv1],
            method = :kmeans,   # earlier reduced-form classifier (the price-groups pipeline is in test_pricegroups.jl)
            K_range = 2:4,
            n_starts = 20,  # small for test speed
            max_iter = 100,
            verbose = false
        )

        # The same run with the instruments built by the package gives the same result
        result_b = ddnl_from_df(df;
            y_col = :y, price_col = :log_price, product_col = :product_id,
            market_col = :market_id, share_col = :market_share, x_cols = [:log_size],
            iv_characteristics = [:log_size], iv_type = :GH,
            method = :kmeans, K_range = 2:4, n_starts = 20, max_iter = 100, verbose = false)
        @test result_b.group_labels == result.group_labels
        @test result_b.estimation.beta_IV ≈ result.estimation.beta_IV
        @test_throws ErrorException ddnl_from_df(df; y_col = :y, x_cols = [:log_size],
            Z_cols = [:gh_iv1], iv_characteristics = [:log_size], verbose = false)

        # Unsold cells: the balanced panel (unsold rows with share 0 and y = 0) and the panel of
        # sold rows only give the same result; instruments are built on the sold rows only
        drop = [(1, 2), (3, 5), (6, 1), (8, 10)]
        isdrop = [(r.product_id, r.market_id) in drop for r in eachrow(df)]
        df_bal = copy(df); df_bal.market_share[isdrop] .= 0.0; df_bal.y[isdrop] .= 0.0
        df_bal.log_price[isdrop] .= 0.0; df_bal.log_size[isdrop] .= 99.0   # junk in unsold rows
        df_sold = df[.!isdrop, :]
        kw = (y_col = :y, price_col = :log_price, product_col = :product_id, market_col = :market_id,
              share_col = :market_share, x_cols = [:log_size], iv_characteristics = [:log_size],
              method = :kmeans, K_range = 2:4, n_starts = 20, max_iter = 100, verbose = false)
        r_bal = ddnl_from_df(df_bal; kw...)
        r_sold = ddnl_from_df(df_sold; kw...)
        @test r_bal.group_labels == r_sold.group_labels
        @test r_bal.estimation.beta_IV ≈ r_sold.estimation.beta_IV
        @test r_sold.data.Y[(1 - 1) * M + 2] == 0 && r_sold.data.shares[1, 2] == 0
        Zs = gandhi_houde_iv(df_sold, [:log_size], :market_id, :product_id)
        @test r_sold.data.Z[(2 - 1) * M + 5, 1] ≈ Zs[findfirst((df_sold.product_id .== 2) .& (df_sold.market_id .== 5)), 1]
        @test r_sold.data.Z[(3 - 1) * M + 5, 1] == 0
        # a sold row with y exactly 0 would be dropped: error
        df_y0 = copy(df); df_y0.y[1] = 0.0
        @test_throws ErrorException ddnl_from_df(df_y0; kw...)
        # duplicated product-market rows: error
        @test_throws ErrorException ddnl_from_df(vcat(df, df[1:1, :]); kw...)
        # DDNLData not in the balanced, product-major layout: error
        bad = DDNLData(result.data.Y[2:end], result.data.X[2:end, :], result.data.prices[2:end],
                       result.data.shares, result.data.product_id[2:end], result.data.market_id[2:end],
                       result.data.Z[2:end, :], J, M, 1)
        @test_throws ErrorException check_layout(bad)
        @test check_layout(result.data) === nothing

        # Basic structure checks
        @test result isa DDNLResult
        @test result.optimal_k in 2:4
        @test length(result.group_labels) == J
        @test all(1 .<= result.group_labels .<= result.optimal_k)
        @test size(result.elasticity_matrix) == (J, J)
        @test nrow(result.elasticity_stats) == result.optimal_k

        # Estimation results
        @test result.estimation isa EstimationResult
        @test length(result.estimation.sigma) == result.optimal_k
        @test length(result.estimation.beta_IV) > 0

        # Elbow results
        @test result.elbow isa ElbowResult
        @test result.elbow.k_star in 2:4
        @test length(result.elbow.ssr_by_k) == 3  # K=2,3,4

        # Classifications
        @test length(result.classifications) == 3
        for cr in result.classifications
            @test cr isa ClassificationResult
            @test cr.ssr > 0
        end
    end
end

# ============================================================================
# instruments.jl — Gandhi-Houde and Hausman instrument construction
# ============================================================================

using DataFrames, Statistics

"""
    gandhi_houde_iv(df::DataFrame, characteristics::Vector{Symbol}, market_col::Symbol, product_col::Symbol;
                    brand_col::Union{Nothing,Symbol} = nothing)

Construct Gandhi-Houde (GH) differentiation instruments for each product-market observation.

The instrument averages over the products of competing brands in the same market:

    GH_{j,x,m} = (1/(J_m - J_{b(j),m})) * Σ_{k in m, b(k) ≠ b(j)} (x_j - x_k)²,

and is 0 if no other brand is sold in the market. This is the specification of the paper,
with `brand_col` the column of brands. With `brand_col = nothing`, each product is its own
brand, so the average runs over the other products in the market:

    GH_{j,x,m} = (1/(J_m - 1)) * Σ_{k in m, k ≠ j} (x_j - x_k)².

The rows of `df` should be the products sold in each market.

# Arguments
- `df::DataFrame`: Panel data with product-market observations.
- `characteristics::Vector{Symbol}`: Column names of characteristics to instrument (e.g., `[:log_unit_size, :log_quantity]`).
- `market_col::Symbol`: Column identifying markets.
- `product_col::Symbol`: Column identifying products.
- `brand_col`: Column identifying brands (or firms); `nothing` treats each product as its own brand.

# Returns
- `Matrix{Float64}`: N × length(characteristics) instrument matrix, where N = nrow(df).
"""
function gandhi_houde_iv(df::DataFrame, characteristics::Vector{Symbol},
                         market_col::Symbol, product_col::Symbol;
                         brand_col::Union{Nothing,Symbol} = nothing)
    n = nrow(df)
    Z = zeros(n, length(characteristics))

    for mkt in unique(df[!, market_col])
        idx = findall(df[!, market_col] .== mkt)
        J_m = length(idx)
        J_m <= 1 && continue
        brands = brand_col === nothing ? nothing : df[idx, brand_col]

        for (c, char) in enumerate(characteristics)
            x = Float64.(df[idx, char])
            sum_x = sum(x)
            sum_x_sq = sum(abs2, x)
            if brands === nothing
                # each product is its own brand: average over the other J_m - 1 products
                # (the term k = j is zero, so only the divisor changes)
                for (i, row_idx) in enumerate(idx)
                    Z[row_idx, c] = (sum_x_sq - 2.0 * sum_x * x[i] + J_m * x[i]^2) / (J_m - 1)
                end
            else
                # sums over the products of each brand in the market
                bsum = Dict{eltype(brands),Tuple{Float64,Float64,Int}}()
                for (i, b) in enumerate(brands)
                    s1, s2, nb = get(bsum, b, (0.0, 0.0, 0))
                    bsum[b] = (s1 + x[i], s2 + x[i]^2, nb + 1)
                end
                for (i, row_idx) in enumerate(idx)
                    s1b, s2b, nb = bsum[brands[i]]
                    n_comp = J_m - nb
                    Z[row_idx, c] = n_comp > 0 ?
                        ((sum_x_sq - s2b) - 2.0 * x[i] * (sum_x - s1b) + n_comp * x[i]^2) / n_comp : 0.0
                end
            end
        end
    end

    return Z
end

"""
    hausman_iv(df::DataFrame, price_col::Symbol, product_col::Symbol, market_col::Symbol)

Construct Hausman instruments: leave-one-out mean price across other markets for the same product.

    hausman_iv_{j,m} = (Σ_{m' ≠ m} price_{j,m'}) / (N_j - 1)

where `N_j` is the number of markets in which product j appears.

# Arguments
- `df::DataFrame`: Panel data with product-market observations.
- `price_col::Symbol`: Column with (log) prices.
- `product_col::Symbol`: Column identifying products.
- `market_col::Symbol`: Column identifying markets.

# Returns
- `Vector{Float64}`: N × 1 instrument vector.
"""
function hausman_iv(df::DataFrame, price_col::Symbol, product_col::Symbol, market_col::Symbol)
    n = nrow(df)
    Z = zeros(n)

    products = unique(df[!, product_col])

    for prod in products
        mask = df[!, product_col] .== prod
        idx = findall(mask)
        n_obs = length(idx)
        n_obs <= 1 && continue

        prices = df[idx, price_col]
        total_price = sum(prices)

        for (i, row_idx) in enumerate(idx)
            # Leave-one-out mean: (total - own) / (n - 1)
            Z[row_idx] = (total_price - prices[i]) / (n_obs - 1)
        end
    end

    return Z
end

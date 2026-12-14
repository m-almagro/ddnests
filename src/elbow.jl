# ============================================================================
# elbow.jl — Distance-elbow method for optimal K selection
# Developed by Milena Almagro and Juan Felipe Herrera.
# ============================================================================

using Statistics

"""
    find_elbow_chord(k_vals::Vector{Int}, ssr_vals::Vector{Float64})

Select optimal K using the maximum perpendicular distance to chord method.

1. Normalizes both axes (K and SSR) to [0, 1].
2. Draws a chord from the first point (k_min, SSR_max) to the last point (k_max, SSR_min).
3. Computes the perpendicular distance from each intermediate point to this chord.
4. Returns the K with the maximum distance (the "elbow").

# Returns
`(k_star, distances)` — the optimal K and the vector of perpendicular distances.
"""
function find_elbow_chord(k_vals::Vector{Int}, ssr_vals::Vector{Float64})
    n = length(k_vals)
    n < 3 && return (k_vals[1], zeros(n))

    # Normalize to [0, 1]
    k_min, k_max = extrema(k_vals)
    ssr_min, ssr_max = extrema(ssr_vals)

    k_range = k_max - k_min
    ssr_range = ssr_max - ssr_min

    k_range == 0 && return (k_vals[1], zeros(n))
    ssr_range == 0 && return (k_vals[1], zeros(n))

    k_norm = (k_vals .- k_min) ./ k_range
    ssr_norm = (ssr_vals .- ssr_min) ./ ssr_range

    # Chord line from first to last point
    p1 = [k_norm[1], ssr_norm[1]]
    p2 = [k_norm[end], ssr_norm[end]]
    line_vec = p2 - p1
    line_len = norm(line_vec)

    # Perpendicular distance from each point to the chord
    distances = zeros(n)
    for i in 1:n
        point = [k_norm[i], ssr_norm[i]]
        # Distance = |cross product| / |line_vec|
        v = point - p1
        distances[i] = abs(v[1] * line_vec[2] - v[2] * line_vec[1]) / line_len
    end

    best_idx = argmax(distances)
    return (k_vals[best_idx], distances)
end

"""
    find_elbow_secondderiv(k_vals::Vector{Int}, ssr_vals::Vector{Float64})

The paper's percentage-drop elbow (Section 4.3.1): with d(k) = [v(k−1) − v(k)]/v(k−1), the k
that maximises d(k) − d(k+1), the fall in the rate of decline. (The name refers to this
second difference of the percentage drops; `ElbowResult.k_secondderiv` holds this candidate.)

1. Computes the percentage SSR drop at each transition: `pct[i] = 100*(SSR[i-1] - SSR[i]) / SSR[i-1]`.
2. Computes the second derivative (deceleration): `Δ²[i] = pct[i] - pct[i+1]`.
3. Returns the K where Δ² is maximum.

# Returns
`(k_star, pct_drops, second_derivs)` — optimal K, percentage drops, and second derivatives.
"""
function find_elbow_secondderiv(k_vals::Vector{Int}, ssr_vals::Vector{Float64})
    n = length(k_vals)
    n < 3 && return (k_vals[1], Float64[], Float64[])

    # Percentage SSR drops
    pct_drops = zeros(n - 1)
    for i in 2:n
        if ssr_vals[i-1] > 0
            pct_drops[i-1] = 100.0 * (ssr_vals[i-1] - ssr_vals[i]) / ssr_vals[i-1]
        end
    end

    # Second derivatives (deceleration)
    second_derivs = zeros(n - 2)
    for i in 1:(n-2)
        second_derivs[i] = pct_drops[i] - pct_drops[i+1]
    end

    best_idx = argmax(second_derivs)
    # The second derivative at index i corresponds to k_vals[i+1]
    return (k_vals[best_idx + 1], pct_drops, second_derivs)
end

"""
    select_k(classifications::Vector{ClassificationResult}, data::DDNLData, opts::DDNLOptions)

Select the optimal number of groups K using both elbow methods.

Validates candidates by checking that IV nesting parameters σ ∈ (0, 1) when possible.
Returns an `ElbowResult`.
"""
function select_k(classifications::Vector{ClassificationResult}, data::DDNLData, opts::DDNLOptions)
    k_vals = [c.k for c in classifications]
    ssr_vals = [c.ssr for c in classifications]

    k_chord, distances = find_elbow_chord(k_vals, ssr_vals)
    k_sd, _, _ = find_elbow_secondderiv(k_vals, ssr_vals)

    candidates = unique([k_chord, k_sd])

    function _sigma_valid(k_cand)
        idx = findfirst(c -> c.k == k_cand, classifications)
        idx === nothing && return false
        cr = classifications[idx]
        try
            est = second_step_estimate(data, cr.groups, cr.k, opts)
            return all(0 .< est.sigma .< 1)
        catch e
            opts.verbose && println("    σ validation failed for K=$k_cand: $e")
            return false
        end
    end

    valid_candidates = filter(_sigma_valid, candidates)
    if !isempty(valid_candidates)
        k_star = maximum(valid_candidates)
    else
        k_star = k_chord  # Paper's fallback: use k_chord
    end

    return ElbowResult(k_chord, k_sd, k_star, ssr_vals, k_vals, distances)
end

# Reduced-form classifier (earlier versions of the paper)

These scripts check the package's reduced-form classifier (`method = :kmeans` / `:em`:
one linear first stage for price, then the grouped fixed-effects demand stage) against
the results of the earlier versions of the paper, produced by the replication pipeline's
`3_group_classifier_Nielsen_extended.jl`, which is now deprecated. The targets in each
script (Table A4 at K = 3; K = 4 with σ = [0.523, 0.807, 0.336, 0.042]; SSR at K = 1, 2)
are those of the reduced-form classifier, not of the current baseline.

The paper's baseline is the two-stage classifier with price groups. Its check against
the replication pipeline is `examples/validate_pricegroups.jl`.

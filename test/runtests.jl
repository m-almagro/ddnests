# Developed by Milena Almagro and Juan Felipe Herrera.
using Test
using ddnests
using DataFrames, Statistics, LinearAlgebra, Random

include("test_utils.jl")
include("test_instruments.jl")
include("test_classification.jl")
include("test_elbow.jl")
include("test_estimation.jl")
include("test_elasticities.jl")
include("test_pipeline.jl")
include("test_pricegroups.jl")

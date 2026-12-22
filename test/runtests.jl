using SegmentationFunctions; sf=SegmentationFunctions
using Test
using Flux
using Random
using Statistics: mean

@testset "SegmentationFunctions.jl" begin
    include("losses_tests.jl")
    include("metrics_tests.jl")
end
module SegmentationFunctions


# import Flux
import Flux: mse, softmax, logsoftmax, ofeltype, epseltype
import ImageCore: clamp01
import Statistics: mean

include("helpers.jl")
include("losses.jl")
include("metrics.jl")


end # module

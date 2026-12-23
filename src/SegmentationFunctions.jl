module SegmentationFunctions


export cross_entropy_loss, ce_loss, focal_loss
export iou_loss, dice_loss, tversky_loss, generalized_dice_loss, gdl
export dice_focal_loss, dfl, generalized_dice_focal_loss, gdfl
export cm_scores, acc_score, f1_score, iou_score, per_class_iou

import Flux: mse, softmax, logsoftmax, ofeltype, epseltype
import ImageCore: clamp01
import Statistics: mean

include("helpers.jl")
include("losses.jl")
include("metrics.jl")


end # module

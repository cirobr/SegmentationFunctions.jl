"""
    iou_loss(yhat, y_onehot; kwargs...)

IoU loss for multi-class semantic segmentation. Computes `1 - IoU`.

Supports background exclusion, void-pixel exclusion, class weighting
and reduction. Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `softmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot) from the loss. Default `true`.
- `average`: `:macro` (default) or `:micro`. Class `weights` apply only to `:macro`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights. Length must equal the number of active classes:
  `C` if `include_background=true`, `C-1` otherwise (background channel omitted).
- `eps`: Small value to avoid division by zero. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function iou_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    average::Symbol = :macro,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    ndims(yhat) == 4 ||
        throw(ArgumentError("yhat must have shape (H, W, C, N)"))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    average in (:macro, :micro) ||
        throw(ArgumentError("average must be :macro or :micro"))

    reduction in (:none, :mean, :sum) ||
        throw(ArgumentError("reduction must be :none, :mean or :sum"))

    if weights !== nothing && average !== :macro
        throw(ArgumentError("weights are only meaningful when average = :macro"))
    end

    # 1. Void mask on the original tensor
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities, then active-class view
    probs = logits ? softmax(yhat; dims=3) : clamp01.(yhat)
    probs  = _active_class_view(probs;  include_background=include_background)
    target = _active_class_view(y_onehot; include_background=include_background)

    # 4. Apply validity mask
    if mask !== nothing
        probs  = probs  .* mask
        target = target .* mask
    end

    # 4. IoU
    if average === :micro
        total_inter = sum(probs .* target; dims=(1, 2, 3))
        total_union = sum(probs .+ target; dims=(1, 2, 3)) .- total_inter
        avg_per_sample = vec(total_inter ./ (total_union .+ eps))

    else  # :macro
        intersection = sum(probs .* target; dims=(1, 2))
        sum_p        = sum(probs;  dims=(1, 2))
        sum_gt       = sum(target; dims=(1, 2))

        union = sum_p .+ sum_gt .- intersection
        iou_per_class = dropdims(intersection ./ (union .+ eps); dims=(1, 2))
        n_active = size(iou_per_class, 1)

        if weights !== nothing
            length(weights) == n_active ||
                throw(ArgumentError(
                    "weights length ($(length(weights))) must equal active classes ($n_active)"
                ))
            w = reshape(weights, :, 1)
            avg_per_sample = vec(sum(iou_per_class .* w; dims=1) ./ sum(w))
        else
            avg_per_sample = vec(sum(iou_per_class; dims=1) ./ n_active)
        end
    end

    # 5. Reduction
    per_sample_loss = 1 .- avg_per_sample

    if reduction === :none
        return per_sample_loss
    elseif reduction === :sum
        return sum(per_sample_loss)
    else
        return mean(per_sample_loss)
    end
end


"""
    cross_entropy_loss(yhat, y_onehot; kwargs...)

Cross-entropy loss for multi-class semantic segmentation.

Supports background exclusion, void-pixel exclusion, class weighting
and reduction. Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `logsoftmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
  When `false`, the background channel is dropped after `logsoftmax` and
  background pixels are excluded from the reduction.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot) from the loss. Default `true`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights. Length must equal the number of active classes:
  `C` if `include_background=true`, `C-1` otherwise (background channel omitted).
- `eps`: Small value used when `logits=false` to avoid `log(0)`. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function cross_entropy_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    ndims(yhat) == 4 ||
        throw(ArgumentError("yhat must have shape (H, W, C, N)"))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    reduction in (:none, :mean, :sum) ||
        throw(ArgumentError("reduction must be :none, :mean or :sum"))

    # 1. Void mask on the original tensor
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)

    # Background pixels have no remaining class after the channel is dropped
    if !include_background
        size(y_onehot, 3) > 1 ||
            throw(ArgumentError(
                "Cannot exclude background: only one class available"
            ))
        foreground = dropdims(
            sum(@view(y_onehot[:, :, 2:end, :]); dims=3) .> 0;
            dims=3,
        )
        valid_pixels = valid_pixels === nothing ? foreground : (valid_pixels .& foreground)
    end

    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Log-probabilities over all classes, then active-class view
    if logits
        log_probs = logsoftmax(yhat; dims=3)
    else
        log_probs = log.(max.(clamp01.(yhat), eps))
    end

    log_probs = _active_class_view(log_probs; include_background=include_background)
    target    = _active_class_view(y_onehot; include_background=include_background)

    # 3. Class weights
    if weights !== nothing
        n_active = size(target, 3)
        length(weights) == n_active ||
            throw(ArgumentError(
                "weights length ($(length(weights))) must equal active classes ($n_active)"
            ))
        w = reshape(weights, 1, 1, :, 1)
        target = target .* w
    end

    # 4. Apply validity mask to the target only
    if mask !== nothing
        target = target .* mask
    end

    # 5. Per-pixel cross-entropy
    per_pixel = -sum(target .* log_probs; dims=3)   # (H, W, 1, N)

    # 6. Reduction
    if reduction === :none
        if mask !== nothing
            valid_per_sample = dropdims(sum(mask; dims=(1, 2)); dims=(1, 2, 3))
            total_per_sample = dropdims(sum(per_pixel; dims=(1, 2)); dims=(1, 2, 3))
            return total_per_sample ./ max.(valid_per_sample, one(eltype(valid_per_sample)))
        else
            return dropdims(mean(per_pixel; dims=(1, 2)); dims=(1, 2, 3))
        end
    end

    if mask !== nothing
        valid_count = sum(mask)
        total = sum(per_pixel)
        return reduction === :sum ? total : total / max(valid_count, one(valid_count))
    else
        return reduction === :sum ? sum(per_pixel) : mean(per_pixel)
    end
end

const ce_loss = cross_entropy_loss


"""
    focal_loss(yhat, y_onehot; kwargs...)

Focal loss for multi-class semantic segmentation.

Modulates cross-entropy by `(1 - p_t)^γ` so that easy examples are
down-weighted. Supports background exclusion, void-pixel exclusion,
class weighting and reduction. Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `logsoftmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
  When `false`, the background channel is dropped after `logsoftmax` and
  background pixels are excluded from the reduction.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot). Default `true`.
- `gamma`: Focusing parameter. Default `2`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights. Length must equal the number of active classes:
  `C` if `include_background=true`, `C-1` otherwise (background channel omitted).
- `eps`: Small value used when `logits=false` to avoid `log(0)`. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function focal_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    gamma::Real = 2,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    ndims(yhat) == 4 ||
        throw(ArgumentError("yhat must have shape (H, W, C, N)"))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    reduction in (:none, :mean, :sum) ||
        throw(ArgumentError("reduction must be :none, :mean or :sum"))

    γ = ofeltype(yhat, gamma)

    # 1. Void mask on the original tensor
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)

    # Background pixels have no remaining class after the channel is dropped
    if !include_background
        size(y_onehot, 3) > 1 ||
            throw(ArgumentError(
                "Cannot exclude background: only one class available"
            ))
        foreground = dropdims(
            sum(@view(y_onehot[:, :, 2:end, :]); dims=3) .> 0;
            dims=3,
        )
        valid_pixels = valid_pixels === nothing ? foreground : (valid_pixels .& foreground)
    end

    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities and log-probabilities over all classes, then active-class view
    if logits
        log_probs = logsoftmax(yhat; dims=3)
        probs     = exp.(log_probs)
    else
        probs     = clamp01.(yhat)
        log_probs = log.(max.(probs, eps))
    end

    probs     = _active_class_view(probs;     include_background=include_background)
    target    = _active_class_view(y_onehot;  include_background=include_background)
    log_probs = _active_class_view(log_probs; include_background=include_background)

    # 3. p_t from the unweighted target, then optional class weights
    pt = sum(probs .* target; dims=3)               # (H, W, 1, N)
    if weights !== nothing
        n_active = size(target, 3)
        length(weights) == n_active ||
            throw(ArgumentError(
                "weights length ($(length(weights))) must equal active classes ($n_active)"
            ))
        w = reshape(weights, 1, 1, :, 1)
        target = target .* w
    end

    # 4. Apply validity mask to the target only
    if mask !== nothing
        target = target .* mask
    end

    # 5. Focal modulation of cross-entropy
    #    p_t = probability of the ground-truth class
    #    FL  = -α_t * (1 - p_t)^γ * log(p_t)
    modulator = (1 .- pt).^γ
    per_pixel = -sum(modulator .* target .* log_probs; dims=3)

    # 6. Reduction
    if reduction === :none
        if mask !== nothing
            valid_per_sample = dropdims(sum(mask; dims=(1, 2)); dims=(1, 2, 3))
            total_per_sample = dropdims(sum(per_pixel; dims=(1, 2)); dims=(1, 2, 3))
            return total_per_sample ./ max.(valid_per_sample, one(eltype(valid_per_sample)))
        else
            return dropdims(mean(per_pixel; dims=(1, 2)); dims=(1, 2, 3))
        end
    end

    if mask !== nothing
        valid_count = sum(mask)
        total = sum(per_pixel)
        return reduction === :sum ? total : total / max(valid_count, one(valid_count))
    else
        return reduction === :sum ? sum(per_pixel) : mean(per_pixel)
    end
end


"""
    dice_loss(yhat, y_onehot; kwargs...)

Soft Dice loss for multi-class semantic segmentation. Computes `1 - Dice`.

Supports background exclusion, void-pixel exclusion, class weighting,
macro/micro averaging and reduction. Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `softmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot). Default `true`.
- `average`: `:macro` (default) or `:micro`. Class `weights` apply only to `:macro`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights. Length must equal the number of active classes:
  `C` if `include_background=true`, `C-1` otherwise.
- `eps`: Small value to avoid division by zero. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function dice_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    average::Symbol = :macro,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    ndims(yhat) == 4 ||
        throw(ArgumentError("yhat must have shape (H, W, C, N)"))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    average in (:macro, :micro) ||
        throw(ArgumentError("average must be :macro or :micro"))

    reduction in (:none, :mean, :sum) ||
        throw(ArgumentError("reduction must be :none, :mean or :sum"))

    if weights !== nothing && average !== :macro
        throw(ArgumentError("weights are only meaningful when average = :macro"))
    end

    # 1. Void mask on the original tensor
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities, then active-class view
    probs = logits ? softmax(yhat; dims=3) : clamp01.(yhat)
    probs  = _active_class_view(probs;  include_background=include_background)
    target = _active_class_view(y_onehot; include_background=include_background)

    # 4. Apply validity mask
    if mask !== nothing
        probs  = probs  .* mask
        target = target .* mask
    end

    # 4. Dice
    if average === :micro
        total_inter = sum(probs .* target; dims=(1, 2, 3))
        total_denom = sum(probs .+ target; dims=(1, 2, 3))
        avg_per_sample = vec((2 .* total_inter) ./ (total_denom .+ eps))

    else  # :macro
        intersection = sum(probs .* target; dims=(1, 2))
        sum_p        = sum(probs;  dims=(1, 2))
        sum_gt       = sum(target; dims=(1, 2))

        denom = sum_p .+ sum_gt
        dice_per_class = (2 .* intersection) ./ (denom .+ eps)
        dice_per_class = dropdims(dice_per_class; dims=(1, 2))
        n_active = size(dice_per_class, 1)

        if weights !== nothing
            length(weights) == n_active ||
                throw(ArgumentError(
                    "weights length ($(length(weights))) must equal active classes ($n_active)"
                ))
            w = reshape(weights, :, 1)
            avg_per_sample = vec(sum(dice_per_class .* w; dims=1) ./ sum(w))
        else
            avg_per_sample = vec(sum(dice_per_class; dims=1) ./ n_active)
        end
    end

    # 5. Reduction
    per_sample_loss = 1 .- avg_per_sample

    if reduction === :none
        return per_sample_loss
    elseif reduction === :sum
        return sum(per_sample_loss)
    else
        return mean(per_sample_loss)
    end
end


"""
    tversky_loss(yhat, y_onehot; kwargs...)

Tversky loss for multi-class semantic segmentation. Computes `1 - Tversky`.

Generalises Dice (`beta = 0.5`) and Jaccard. Supports background
exclusion, void-pixel exclusion, class weighting, macro/micro averaging
and reduction. Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `softmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot). Default `true`.
- `beta`: Weight of false negatives (`alpha = 1 - beta` weights false positives). Default `0.7`.
- `average`: `:macro` (default) or `:micro`. Class `weights` apply only to `:macro`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights. Length must equal the number of active classes:
  `C` if `include_background=true`, `C-1` otherwise.
- `eps`: Small value to avoid division by zero. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function tversky_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    beta::Real = 0.7,
    average::Symbol = :macro,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    ndims(yhat) == 4 ||
        throw(ArgumentError("yhat must have shape (H, W, C, N)"))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    average in (:macro, :micro) ||
        throw(ArgumentError("average must be :macro or :micro"))

    reduction in (:none, :mean, :sum) ||
        throw(ArgumentError("reduction must be :none, :mean or :sum"))

    if weights !== nothing && average !== :macro
        throw(ArgumentError("weights are only meaningful when average = :macro"))
    end

    β = ofeltype(yhat, beta)
    α = 1 - β

    # 1. Void mask on the original tensor
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities, then active-class view
    probs = logits ? softmax(yhat; dims=3) : clamp01.(yhat)
    probs  = _active_class_view(probs;  include_background=include_background)
    target = _active_class_view(y_onehot; include_background=include_background)

    # 4. Apply validity mask
    if mask !== nothing
        probs  = probs  .* mask
        target = target .* mask
    end

    # 4. Tversky
    #    T = TP / (TP + α·FP + β·FN)   with α = 1 - β
    if average === :micro
        tp = sum(probs .* target; dims=(1, 2, 3))
        fp = sum(probs .* (1 .- target); dims=(1, 2, 3))
        fn = sum((1 .- probs) .* target; dims=(1, 2, 3))
        avg_per_sample = vec(tp ./ (tp .+ α .* fp .+ β .* fn .+ eps))

    else  # :macro
        tp = sum(probs .* target; dims=(1, 2))
        fp = sum(probs .* (1 .- target); dims=(1, 2))
        fn = sum((1 .- probs) .* target; dims=(1, 2))

        tversky_per_class = tp ./ (tp .+ α .* fp .+ β .* fn .+ eps)
        tversky_per_class = dropdims(tversky_per_class; dims=(1, 2))
        n_active = size(tversky_per_class, 1)

        if weights !== nothing
            length(weights) == n_active ||
                throw(ArgumentError(
                    "weights length ($(length(weights))) must equal active classes ($n_active)"
                ))
            w = reshape(weights, :, 1)
            avg_per_sample = vec(sum(tversky_per_class .* w; dims=1) ./ sum(w))
        else
            avg_per_sample = vec(sum(tversky_per_class; dims=1) ./ n_active)
        end
    end

    # 5. Reduction
    per_sample_loss = 1 .- avg_per_sample

    if reduction === :none
        return per_sample_loss
    elseif reduction === :sum
        return sum(per_sample_loss)
    else
        return mean(per_sample_loss)
    end
end


"""
    generalized_dice_loss(yhat, y_onehot; kwargs...)

Generalised Dice Loss (Sudre et al.) for multi-class semantic segmentation.
Class weights are defined as the inverse squared volume.

Supports background exclusion, void-pixel exclusion and reduction.
Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards. This matches the order
used by the other losses.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `softmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot). Default `true`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `eps`: Small value to avoid division by zero. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).

# Notes
Weights are computed per sample from the (masked, active) target volumes.
Classes with zero support receive weight 0 and do not contribute.
Works for 1 class, few classes and many classes.
"""
function generalized_dice_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    reduction::Symbol = :mean,
    eps = epseltype(yhat),
)
    ndims(yhat) == 4 ||
        throw(ArgumentError("yhat must have shape (H, W, C, N)"))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    reduction in (:none, :mean, :sum) ||
        throw(ArgumentError("reduction must be :none, :mean or :sum"))

    # 1. Void mask on the original tensor
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities, then active-class view
    probs = logits ? softmax(yhat; dims=3) : clamp01.(yhat)
    probs  = _active_class_view(probs;  include_background=include_background)
    target = _active_class_view(y_onehot; include_background=include_background)

    # 4. Apply validity mask
    if mask !== nothing
        probs  = probs  .* mask
        target = target .* mask
    end

    # 4. Per-class volumes and weights  → shape (1, 1, C_active, N)
    #    w_c = 1 / (volume_c)^2   (0 when volume_c == 0)
    vol = sum(target; dims=(1, 2))                 # (1, 1, C, N)
    w   = 1 ./ (vol .^ 2 .+ eps)
    w   = ifelse.(vol .> 0, w, zero(w))                  # absent classes → weight 0

    # 5. Weighted intersection and denominator
    inter = sum(w .* sum(probs .* target; dims=(1, 2)); dims=3)
    denom = sum(w .* sum(probs .+ target; dims=(1, 2)); dims=3)

    # 6. Per-sample GDL
    gdl_per_sample = vec(1 .- (2 .* inter) ./ (denom .+ eps))

    # 7. Reduction
    if reduction === :none
        return gdl_per_sample
    elseif reduction === :sum
        return sum(gdl_per_sample)
    else
        return mean(gdl_per_sample)
    end
end

const gdl = generalized_dice_loss


"""
    dice_focal_loss(yhat, y_onehot; kwargs...)

Combined Dice + Focal loss for multi-class semantic segmentation.

Supports the full set of options from both constituent losses
(background exclusion, void-pixel exclusion, class weighting, averaging,
reduction, focusing parameter). Inputs must have shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards. This matches the order
used by `dice_loss` and `focal_loss`.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `softmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot). Default `true`.
- `dice_weight`: Weight of the Dice term. Default `1`.
- `focal_weight`: Weight of the Focal term. Default `1`.
- `gamma`: Focusing parameter for the Focal term. Default `2`.
- `average`: `:macro` (default) or `:micro` (passed to Dice).
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights (used by both terms when applicable).
  Length must equal the number of active classes.
- `eps`: Small value for numerical stability. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function dice_focal_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    dice_weight::Real = 1,
    focal_weight::Real = 1,
    gamma::Real = 2,
    average::Symbol = :macro,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    d = dice_loss(
        yhat, y_onehot;
        logits=logits,
        include_background=include_background,
        exclude_voids=exclude_voids,
        average=average,
        reduction=reduction,
        weights=weights,
        eps=eps,
    )

    f = focal_loss(
        yhat, y_onehot;
        logits=logits,
        include_background=include_background,
        exclude_voids=exclude_voids,
        gamma=gamma,
        reduction=reduction,
        weights=weights,
        eps=eps,
    )

    dw = ofeltype(yhat, dice_weight)
    fw = ofeltype(yhat, focal_weight)
    return dw .* d .+ fw .* f
end

const dfl = dice_focal_loss


"""
    generalized_dice_focal_loss(yhat, y_onehot; kwargs...)

Combined Generalised Dice + Focal loss for multi-class semantic segmentation.

    L = λ_gdl * GDL + λ_focal * FocalLoss

GDL uses automatic inverse-squared-volume class weights. Supports the
full set of options from both constituent losses (background exclusion,
void-pixel exclusion, reduction, focusing parameter). Inputs must have
shape `(H, W, C, N)`.

Void mask is computed on the original one-hot tensor; background
channel (if excluded) is dropped afterwards.

# Arguments
- `yhat`: Predictions (logits or probabilities), shape `(H, W, C, N)`.
- `y_onehot`: One-hot ground truth, same shape.
- `logits`: Applies `softmax` on channel dimension if `true` (default).
- `include_background`: Whether to include the first class (background). Default `true`.
- `exclude_voids`: Whether to exclude void pixels (all-zero one-hot). Default `true`.
- `gdl_weight`: Weight of the Generalised Dice term. Default `1`.
- `focal_weight`: Weight of the Focal term. Default `1`.
- `gamma`: Focusing parameter for the Focal term. Default `2`.
- `reduction`: `:mean` (default), `:sum`, or `:none`.
- `weights`: Per-class weights passed to the Focal term only
  (GDL computes its own inverse-square weights). Length must equal the
  number of active classes when supplied.
- `eps`: Small value for numerical stability. Default is `eps(eltype(yhat))`.

# Returns
Scalar loss (or vector of length `N` if `reduction = :none`).
"""
function generalized_dice_focal_loss(
    yhat::AbstractArray,
    y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    gdl_weight::Real = 1,
    focal_weight::Real = 1,
    gamma::Real = 2,
    reduction::Symbol = :mean,
    weights::Union{AbstractVector,Nothing} = nothing,
    eps = epseltype(yhat),
)
    g = generalized_dice_loss(
        yhat, y_onehot;
        logits=logits,
        include_background=include_background,
        exclude_voids=exclude_voids,
        reduction=reduction,
        eps=eps,
    )

    f = focal_loss(
        yhat, y_onehot;
        logits=logits,
        include_background=include_background,
        exclude_voids=exclude_voids,
        gamma=gamma,
        reduction=reduction,
        weights=weights,
        eps=eps,
    )

    gw = ofeltype(yhat, gdl_weight)
    fw = ofeltype(yhat, focal_weight)
    return gw .* g .+ fw .* f
end

const gdfl = generalized_dice_focal_loss
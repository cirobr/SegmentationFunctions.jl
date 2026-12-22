"""
    cm_scores(yhat, y_onehot; kwargs...)

Computes global confusion-matrix counts (tp, tn, fp, fn).

Intended for binary (or multi-label) use.  Void pixels are excluded
before any class slicing.  Background exclusion (when requested) is
performed after the void mask has been built.

# Arguments
- `yhat`, `y_onehot`: shape `(H, W, C, N)`
- `logits`: apply softmax on channel dim when `true`
- `include_background`: keep channel 1 when `true` (default)
- `exclude_voids`: drop all-zero one-hot pixels when `true` (default)

# Returns
Tuple `(tp, tn, fp, fn)` of scalar counts.
"""
function cm_scores(yhat::AbstractArray, y_onehot::AbstractArray;
                   logits::Bool = true,
                   include_background::Bool = true,
                   exclude_voids::Bool = true,
                   )

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))

    # 1. Void mask on the original tensor (before class selection)
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities, then optional background drop
    probs = logits ? softmax(yhat; dims=3) : clamp01.(yhat)
    probs  = _active_class_view(probs;  include_background=include_background)
    target = _active_class_view(y_onehot; include_background=include_background)

    # 3. Apply validity mask
    if mask !== nothing
        probs  = probs  .* mask
        target = target .* mask
    end

    mid = ofeltype(probs, 0.5)
    ŷ = probs  .> mid
    y = target .> mid

    tp = sum(ŷ .* y)
    tn = sum((1 .- ŷ) .* (1 .- y))
    fp = sum(ŷ .* (1 .- y))
    fn = sum((1 .- ŷ) .* y)

    return (tp, tn, fp, fn)
end


"""
    acc_score(yhat, y_onehot; kwargs...)

Binary accuracy (with void / background handling).
"""
function acc_score(yhat::AbstractArray, y_onehot::AbstractArray;
                   logits::Bool = true,
                   include_background::Bool = true,
                   exclude_voids::Bool = true,
                   eps = epseltype(yhat),
                   )

    ϵ = ofeltype(yhat, eps)
    tp, tn, fp, fn = cm_scores(yhat, y_onehot;
                               logits=logits,
                               include_background=include_background,
                               exclude_voids=exclude_voids)
    return (tp + tn) / max(tp + tn + fp + fn, ϵ)
end


"""
    f1_score(yhat, y_onehot; kwargs...)

Binary F1 / Dice score (with void / background handling).
"""
function f1_score(yhat::AbstractArray, y_onehot::AbstractArray;
                  logits::Bool = true,
                  include_background::Bool = true,
                  exclude_voids::Bool = true,
                  eps = epseltype(yhat),
                  )

    ϵ = ofeltype(yhat, eps)
    tp, _, fp, fn = cm_scores(yhat, y_onehot;
                              logits=logits,
                              include_background=include_background,
                              exclude_voids=exclude_voids)
    return (2 * tp) / max(2 * tp + fp + fn, ϵ)
end


"""
    iou_score(yhat, y_onehot; kwargs...)
    jaccard_score(yhat, y_onehot; kwargs...)

Binary IoU / Jaccard score (with void / background handling).
"""
function iou_score(yhat::AbstractArray, y_onehot::AbstractArray;
                   logits::Bool = true,
                   include_background::Bool = true,
                   exclude_voids::Bool = true,
                   eps = epseltype(yhat),
                   )

    ϵ = ofeltype(yhat, eps)
    tp, _, fp, fn = cm_scores(yhat, y_onehot;
                              logits=logits,
                              include_background=include_background,
                              exclude_voids=exclude_voids)
    return tp / max(tp + fp + fn, ϵ)
end

jaccard_score = iou_score


"""
    per_class_iou(yhat, y_onehot; kwargs...)

Soft per-class IoU for HWCN inputs.

Void mask is computed on the original one-hot tensor; background
channel is dropped afterwards (when requested).  This matches the
order used by `iou_loss`.

# Arguments
- `reduction`:
  - `:none`  → Vector of length C_active
  - `:mean`  → scalar mIoU
  - `:micro` → scalar global/micro IoU
  - `:sum`   → sum of per-class IoUs

# Returns
Vector or scalar of `eltype(yhat)`.
"""
function per_class_iou(yhat::AbstractArray, y_onehot::AbstractArray;
                       logits::Bool = true,
                       include_background::Bool = true,
                       exclude_voids::Bool = true,
                       reduction::Symbol = :none,
                       eps = epseltype(yhat))

    size(yhat) == size(y_onehot) ||
        throw(ArgumentError("yhat and y_onehot must have the same shape"))
    reduction in (:none, :mean, :sum, :micro) ||
        throw(ArgumentError("reduction must be :none, :mean, :sum or :micro"))

    ϵ = ofeltype(yhat, eps)

    # void mask (helpers left untouched)
    valid_pixels = _valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
           reshape(valid_pixels, size(y_onehot,1), size(y_onehot,2), 1, size(y_onehot,4))
    if mask !== nothing
        mask = copy(mask)          # dense
    end

    # probabilities + active classes
    probs = logits ? softmax(yhat; dims=3) : clamp01.(yhat)
    probs  = copy(_active_class_view(probs;  include_background=include_background))
    target = copy(_active_class_view(y_onehot; include_background=include_background))

    if mask !== nothing
        probs  = probs  .* mask
        target = target .* mask
    end

    # heavy work stays on GPU
    intersection = sum(probs .* target; dims=(1, 2))
    sum_p        = sum(probs;           dims=(1, 2))
    sum_t        = sum(target;          dims=(1, 2))

    # tiny reduced tensors → CPU (avoids the failing 1-D GPU broadcast)
    intersection = Array(intersection)
    sum_p        = Array(sum_p)
    sum_t        = Array(sum_t)

    union_sum = sum_p .+ sum_t .- intersection
    iou_per_class = dropdims(
        mean(intersection ./ (union_sum .+ ϵ); dims=(1, 2, 4));
        dims=(1, 2, 4)
    )

    if reduction === :mean
        return mean(iou_per_class)
    elseif reduction === :sum
        return sum(iou_per_class)
    elseif reduction === :micro
        return sum(intersection) / (sum(union_sum) + ϵ)
    else
        return iou_per_class
    end
end
H, W, C, N = 12, 24, 5, 4
Random.seed!(1234)
yhat = randn(Float32, (H, W, C, N))  # logits: negatives and positives
y    = rand(Bool, (H, W, C, N))
@test iou_loss(yhat, y; logits=true)    ≈ 0.8276739f0
@test dice_loss(yhat, y; logits=true)   ≈ 0.7061999f0
@test tversky_loss(yhat, y;logits=true, beta=0.5) ≈ 0.7061999f0 # dice_loss reduction
@test tversky_loss(yhat, y;logits=true) ≈ 0.7502529f0
@test gdl(yhat, y; logits=true)         ≈ 0.70684546f0
@test ce_loss(yhat, y; logits=true)     ≈ 5.022745f0
@test focal_loss(yhat, y; logits=true)  ≈ 1.2825178f0
@test dfl(yhat, y; logits=true)         ≈ 1.9887177f0
@test gdfl(yhat, y; logits=true)        ≈ 1.9893632f0

weights = 1:C
weights = weights ./ sum(weights) .|> Float32
@test iou_loss(yhat, y; logits=true, weights=weights)    ≈ 0.83046573f0
@test dice_loss(yhat, y; logits=true, weights=weights)   ≈ 0.7102634f0
@test tversky_loss(yhat, y;logits=true, beta=0.5, weights=weights) ≈ 0.7102634f0 # dice_loss reduction
@test tversky_loss(yhat, y;logits=true, weights=weights) ≈ 0.7537894f0
@test focal_loss(yhat, y; logits=true, weights=weights)  ≈ 0.25476813f0
@test ce_loss(yhat, y; logits=true, weights=weights)     ≈ 1.0094185f0
@test dfl(yhat, y; logits=true, weights=weights)         ≈ 0.9650315f0
@test gdfl(yhat, y; logits=true, weights=weights)        ≈ 0.9616136f0

@test iou_loss(yhat, y; logits=true, average=:micro)  ≈ 0.8274188f0
@test dice_loss(yhat, y; logits=true, average=:micro) ≈ 0.70564723f0
@test tversky_loss(yhat, y; logits=true, beta=0.5, average=:micro) ≈ 0.70564723f0 # dice loss reduction
@test tversky_loss(yhat, y; logits=true, average=:micro) ≈ 0.7498421f0

loss_per_sample = iou_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = dice_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = tversky_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = gdl(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = ce_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = focal_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = dfl(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = gdfl(yhat, y; logits=true, weights=weights, reduction=:none)
@test length(loss_per_sample) == N

# cross-entropy: probabilities, stability, background exclusion
probs = softmax(yhat; dims=3)
@test ce_loss(probs, y; logits=false) ≈ ce_loss(yhat, y; logits=true)

y_onehot = zeros(Float32, H, W, C, N)
for n in 1:N, w in 1:W, h in 1:H
    y_onehot[h, w, rand(1:C), n] = 1
end
@test ce_loss(yhat, y_onehot; logits=true, exclude_voids=false) ≈
      Flux.logitcrossentropy(permutedims(yhat, (3, 1, 2, 4)),
                             permutedims(y_onehot, (3, 1, 2, 4)))

extreme = reshape(Float32[1000, -1000, 0], 1, 1, 3, 1)
wrong   = reshape(Float32[0, 1, 0], 1, 1, 3, 1)
@test ce_loss(extreme, wrong; logits=true, exclude_voids=false) ≈ 2000f0

y_bg = zeros(Float32, H, W, C, N)
for n in 1:N, w in 1:W, h in 1:H
    y_bg[h, w, iseven(h) ? 1 : 2, n] = 1
end
lp = logsoftmax(yhat; dims=3)
fg = y_bg[:, :, 2, :] .> 0
fg_ce = sum((-lp[:, :, 2, :]) .* fg) / sum(fg)
@test ce_loss(yhat, y_bg; logits=true, include_background=false, exclude_voids=false) ≈ fg_ce

# focal: probabilities, gamma=0, weights, stability, background exclusion
@test focal_loss(probs, y; logits=false) ≈ focal_loss(yhat, y; logits=true)
@test focal_loss(yhat, y_onehot; gamma=0, exclude_voids=false) ≈
      ce_loss(yhat, y_onehot; exclude_voids=false)
@test focal_loss(yhat, y_onehot; exclude_voids=false, weights=fill(2f0, C)) ≈
      2 * focal_loss(yhat, y_onehot; exclude_voids=false)
@test focal_loss(extreme, wrong; logits=true, exclude_voids=false, gamma=0) ≈ 2000f0
@test isfinite(focal_loss(yhat, y_onehot; exclude_voids=false,
                          weights=fill(2f0, C), gamma=2.5))

p = softmax(yhat; dims=3)
pt = p[:, :, 2, :]
fg_fl = sum((-(1 .- pt).^2 .* lp[:, :, 2, :]) .* fg) / sum(fg)
@test focal_loss(yhat, y_bg; logits=true, include_background=false, exclude_voids=false) ≈ fg_fl

H, W, C, N = 12, 24, 5, 4
Random.seed!(1234)
yhat = randn(Float32, (H, W, C, N))  # logits: negatives and positives
y    = rand(Bool, (H, W, C, N))
@test sf.iou_loss(yhat, y; logits=true)    ≈ 0.8276739f0
@test sf.dice_loss(yhat, y; logits=true)   ≈ 0.7061999f0
@test sf.tversky_loss(yhat, y;logits=true, beta=0.5) ≈ 0.7061999f0 # dice_loss reduction
@test sf.tversky_loss(yhat, y;logits=true) ≈ 0.7502529f0
@test sf.gdl(yhat, y; logits=true)         ≈ 0.70684546f0
@test sf.ce_loss(yhat, y; logits=true)     ≈ 5.022745f0
@test sf.focal_loss(yhat, y; logits=true)  ≈ 1.2825178f0
@test sf.dfl(yhat, y; logits=true)         ≈ 1.9889734f0
@test sf.gdfl(yhat, y; logits=true)        ≈ 1.9896191f0

weights = 1:C
weights = weights ./ sum(weights) .|> Float32
@test sf.iou_loss(yhat, y; logits=true, weights=weights)    ≈ 0.83046573f0
@test sf.dice_loss(yhat, y; logits=true, weights=weights)   ≈ 0.7102634f0
@test sf.tversky_loss(yhat, y;logits=true, beta=0.5, weights=weights) ≈ 0.7102634f0 # dice_loss reduction
@test sf.tversky_loss(yhat, y;logits=true, weights=weights) ≈ 0.7537894f0
@test sf.focal_loss(yhat, y; logits=true, weights=weights)  ≈ 0.7940712f0
@test sf.ce_loss(yhat, y; logits=true, weights=weights)     ≈ 1.0094185f0
@test sf.dfl(yhat, y; logits=true, weights=weights)         ≈ 1.5043346f0
@test sf.gdfl(yhat, y; logits=true, weights=weights)        ≈ 1.5009167f0

@test sf.iou_loss(yhat, y; logits=true, average=:micro)  ≈ 0.8274188f0
@test sf.dice_loss(yhat, y; logits=true, average=:micro) ≈ 0.70564723f0
@test sf.tversky_loss(yhat, y; logits=true, beta=0.5, average=:micro) ≈ 0.70564723f0 # dice loss reduction
@test sf.tversky_loss(yhat, y; logits=true, average=:micro) ≈ 0.7498421f0

loss_per_sample = sf.iou_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.dice_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.tversky_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.gdl(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.ce_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.focal_loss(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.dfl(yhat, y; logits=true, reduction=:none)
@test length(loss_per_sample) == N
loss_per_sample = sf.gdfl(yhat, y; logits=true, weights=weights, reduction=:none)
@test length(loss_per_sample) == N

H, W, C, N = 12, 24, 5, 4

Random.seed!(1234)
yhat = randn(Float32, (H, W, C, N))  # logits: negatives and positives
y    = rand(Bool, (H, W, C, N))
@test sf.acc_score(yhat, y; logits=true) ≈ 0.50503474f0
@test sf.f1_score(yhat, y; logits=true)  ≈ 0.12999696f0
@test sf.iou_score(yhat, y; logits=true) ≈ 0.06951697f0
@test sf.per_class_iou(yhat, y; logits=true, reduction=:mean) ≈ 0.17232612f0

yhat = Flux.softmax(yhat; dims=3)  # probabilities in [0, 1]
@test sf.acc_score(yhat, y; logits=false) ≈ 0.50503474f0
@test sf.f1_score(yhat, y; logits=false)  ≈ 0.12999696f0
@test sf.iou_score(yhat, y; logits=false) ≈ 0.06951697f0
@test sf.per_class_iou(yhat, y; logits=false, reduction=:mean) ≈ 0.17232612f0
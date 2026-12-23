![alt text](https://github.com/cirobr/TinyMachines.jl/blob/main/images/logo-name-tm.png?raw=true)

# SegmentationFunctions

[![Build Status](https://github.com/cirobr/SegmentationFunctions.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/cirobr/SegmentationFunctions.jl/actions/workflows/CI.yml?query=branch%3Amain)

Julia/Flux implementation of standard losses and metrics for semantic image segmentation.

All functions expect tensors of shape `(H, W, C, N)` (height × width × classes × batch).

All functions are GPU-friendly. Loss functions are AD-friendly (Zygote) and support mixed-precision training.

## Installation

```julia
using Pkg
Pkg.add("SegmentationFunctions")
```

## Example

```julia
using SegmentationFunctions
using Flux
using Random

# yhat: logits (H, W, C, N), y: one-hot (H, W, C, N)
yhat = randn(Float32, (32,32,19,4))  # synthetic data
y    = rand(0:18, (32,32,4)) # synthetic data
y_onehot = Flux.onehotbatch(y, 0:18) |> x->permutedims(x,(2,3,1,4))
loss = cross_entropy_loss(yhat, y_onehot; logits=true, include_background=false)
```

## Losses

| Function | Alias | Type | Notes |
|----------|-------|------|-------|
| `cross_entropy_loss` | `ce_loss` | Pixel | Optional class weights |
| `focal_loss` | — | Pixel | Focusing parameter `gamma` |
| `iou_loss` | — | Region | Macro / micro averaging |
| `dice_loss` | — | Region | Macro / micro averaging |
| `tversky_loss` | — | Region | `beta` controls FP/FN trade-off |
| `generalized_dice_loss` | `gdl` | Region | Automatic inverse-square volume weights |
| `dice_focal_loss` | `dfl` | Composite | Weighted sum of Dice + Focal |
| `generalized_dice_focal_loss` | `gdfl` | Composite | Weighted sum of GDL + Focal |

### Common keyword arguments

- `logits::Bool = true` — apply softmax / log-softmax on the class dimension.
- `include_background::Bool = true` — keep or drop the background channel.
- `exclude_voids::Bool = true` — ignore pixels whose one-hot target is all zeros.
- `reduction::Symbol = :mean` — `:mean`, `:sum` or `:none` (per-sample vector).
- `weights` — optional per-class weight vector (length = number of active classes).
- `eps` — numerical stability constant (defaults to machine epsilon of the input).

Region-based losses additionally accept `average = :macro` or `:micro`.

## Metrics

| Function | Description |
|----------|-------------|
| `cm_scores` | Global TP, TN, FP, FN (confusion-matrix counts) |
| `acc_score` | Pixel accuracy |
| `f1_score` | Binary F1 / Dice |
| `iou_score` | Binary IoU / Jaccard |
| `per_class_iou` | Soft per-class IoU (supports `:mean`, `:sum`, `:none`, `:micro`) |

Metrics share the same `logits`, `include_background` and `exclude_voids` options as the losses.

## Design notes

- Void handling is performed **before** background removal, matching common segmentation practice.
- All reductions are consistent: `reduction = :none` returns a vector of length `N` (one value per sample).
- Generalized Dice uses the classic inverse-square volume weighting $\(w_c = 1 / (\sum_i t_{c,i})^2\)$.
- The package is intentionally lightweight and depends only on Flux + ImageCore.

## Credits

- Julia/Flux implementation: Ciro B. Rosa  
  GitHub: https://github.com/cirobr  
  LinkedIn: https://www.linkedin.com/in/cirobrosa/
- Design assistance and code sketches: Grok (xAI).
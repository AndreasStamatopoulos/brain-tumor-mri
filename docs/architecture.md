# Hybrid segmentation architecture

The encoder extracts local features with ResNet-34. Swin blocks connect nearby windows at two resolutions. At the bottleneck, SS2D scans the feature map in four directions. The decoder uses cross-attention on the deepest skip and concatenates the remaining skips.

![Encoder, SS2D bottleneck and decoder of the hybrid model shared by experiments A and B](hybrid-architecture.png)

*Figure 5.1 from the [NTUA diploma thesis](../README.md#thesis), p. 224. The upper-right image shows the BRISC reference annotation. The model outputs a 224 × 224 map of logits.*

## Tensor dimensions

Both experiments use **27,532,121 trainable parameters**. See the [PyTorch implementation](../hybrid/a/hybrid_model.py) and [architecture specification](../hybrid/a/experiment_config.py).

| Stage | Output tensor, excluding batch | Connection |
|---|---|---|
| Input | 3×224×224 | Replicated grayscale, ImageNet normalization |
| ResNet34 stem | 64×112×112 | Saved high-resolution skip |
| Max-pool + layer1 | 64×56×56 | Saved skip |
| Layer2 + Swin pair | 128×28×28 | Feeds layer3 and decoder skip |
| Layer3 + Swin pair | 256×14×14 | Feeds layer4 and deep skip |
| Dilated layer4 | 512×14×14 | No final spatial downsampling |
| Residual SS2D | 512×14×14 | Four selective scans, merged in original geometry |
| 1×1 projection + cross-attention + DoubleConv | 256×14×14 | Q from bottleneck, K/V from layer3/Swin |
| Upsample + skip + DoubleConv | 128×28×28 | Encoder2 skip |
| Upsample + skip + DoubleConv | 64×56×56 | Encoder1 skip |
| Upsample + skip + DoubleConv | 32×112×112 | Stem skip |
| Upsample + DoubleConv + 1×1 head | 1×224×224 | Foreground logit |

## SS2D definition

The residual branch applies channel LayerNorm, a linear projection into content/gate branches, a depthwise 3×3 spatial convolution and SiLU on the content branch. It forms four sequences: row-major forward/reverse and column-major forward/reverse. Each route has its own input-dependent B/C/delta projections and A/D parameters.

For each position t and state component n:

$$
A=-\exp(A_{\log}),\qquad
\Delta_t=\operatorname{softplus}(W_\Delta r_t+b_\Delta),
$$

$$
h_t=\exp(\Delta_t A)\odot h_{t-1}+\Delta_t B_t u_t,
\qquad y_t=C_t h_t+D u_t.
$$

The channel/state products and reduction are explicit in `scan_chunk`. There are 1,024 inner channels, state size 16, delta rank 32 and sequence length 196. Initial delta is sampled log-uniformly in [0.001, 0.1], with a 0.0001 floor, through inverse softplus bias initialization. Initial A contains negative integers −1…−16 per channel; D starts at 1.

After inverse spatial reordering, the four route outputs are summed, channel-normalized and gated by SiLU of the projected gate branch. A linear output projection returns 512 channels and is added to the original block input. No extra MLP is used. All operations in the benchmark use FP32. All parameters receive the common SGD weight decay; the implementation does not silently introduce Mamba-specific optimizer groups.

Pure PyTorch scripted recurrence is used with reentrant activation checkpointing over 16 positions. Reentrant checkpointing was chosen because non-reentrant saved-tensor hooks interact with TorchScript graph optimization. This implementation uses ordinary `loss.backward()`; higher-order derivatives through the checkpointed path are not part of the training pipeline. The uncheckpointed recurrence has passed finite-difference gradient checking; checkpointed outputs and all input/parameter gradients match the uncheckpointed path in the test suite.

## Attention and initialization

Swin uses torchvision's V1 `SwinTransformerBlock`, regular/shifted window pairs, window 7, shifts 0/3, MLP ratio 4, LayerNorm eps 1e-5, 4 heads at C=128 and 8 heads at C=256. Attention/dropout/drop-path probabilities are zero. Only ResNet34 is pretrained; the Swin pairs are initialized from scratch. Linear layers in Swin and cross-attention use truncated-normal std 0.02; SS2D retains its explicit initializers. Decoder/fusion convolutions use Kaiming fan-out initialization and BatchNorm scale=1/bias=0. The encoder is never included in decoder reinitialization.

For deep cross-attention, both tensors have 196 spatial positions and 256 channels. Separate LayerNorm is applied to decoder and encoder features; separate projections produce 128-wide Q/K/V. Four heads of width 32 use softmax(QKᵀ/√32)V. The output projection restores 256 channels for a residual sum with the projected bottleneck, followed by two 3×3 Conv–BatchNorm–ReLU layers.

Upsampling uses learned 2×2 stride-2 transposed convolutions. Feature dimensions are checked rather than silently interpolated. The final 224×224 refinement has 16 channels before the one-logit head. New architecture defaults above were fixed before any BRISC run.

## Primary references

- Chen et al., *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation* (2021): https://arxiv.org/abs/2102.04306
- Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows* (2021): https://arxiv.org/abs/2103.14030
- Torchvision Swin implementation: https://docs.pytorch.org/vision/stable/_modules/torchvision/models/swin_transformer.html
- Liu et al., *VMamba: Visual State Space Model* (NeurIPS 2024): https://arxiv.org/abs/2401.10166
- VMamba author repository: https://github.com/MzeroMiko/VMamba
- Petit et al., *U-Net Transformer: Self and Cross Attention for Medical Image Segmentation* (2021): https://arxiv.org/abs/2103.06104
- PyTorch checkpoint documentation: https://docs.pytorch.org/docs/stable/checkpoint.html

The VMamba paper motivates the four-route SS2D mechanism; this package uses a local PyTorch recurrence rather than the authors' fused kernels. The cross-attention placement and narrow projections are this experiment's design choices. No claim of equivalence to a complete VMamba or U-Transformer architecture is made.

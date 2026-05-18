# ConvNeXt-SE Urban Sound Tagger

A ConvNeXt-based deep learning architecture for multi-label audio classification with a mel-spectrogram frontend, SE-enhanced ConvNeXt blocks, staged configurations of blocks, and an MLP classifier head.


## Model Architecture

| Component                  | Shared configuration                                                                                  |
| -------------------------- | ----------------------------------------------------------------------------------------------------- |
| Input frontend             | Log mel-spectrogram from raw audio, single-channel input.                                             |
| Backbone                   | ConvNeXt-style 2D CNN.                                                                                |
| Stem                       | Conv2d(1 → 64, kernel_size=2, stride=2) + LayerNorm.                                                  |
| Stage 1                    | 2 ConvNeXt blocks, 64 channels.                                                                       |
| Stage 2                    | 2 ConvNeXt blocks, 128 channels.                                                                      |
| Stage 3                    | 6 ConvNeXt blocks, 256 channels.                                                                      |
| Stage 4                    | 2 ConvNeXt blocks, 512 channels.                                                                      |
| ConvNeXt block             | Depthwise conv kernel_size=9, LayerNorm, Linear(dim → 4dim), GELU, Linear(4dim → dim), residual path. |
| Channel attention          | Squeeze-and-Excitation in every block.                                                                |
| Regularization             | DropPath / stochastic depth with rate up to 0.2.                                                      |
| Global feature aggregation | Adaptive pooling over time-frequency features.                                                        |
| Pool projection            | Linear projection after pooling, followed by LayerNorm, GELU, and Dropout.                            |
| Classifier                 | MLP head: 512 → 256 → 23 with LayerNorm, GELU, Dropout.                                               |
| Output                     | 23 logits for multi-label prediction.                                                                 |

- ConvNeXt backbone with depths [2, 2, 6, 2] and channel dimensions [64, 128, 256, 512].

- DropPath rate of 0.2.

- Training augmentation through SpecAugment across all variants.

- Rare-class Mixup enabled to improve robustness on infrequent classes.


## Evaluation (SONYC-UST Test Split)
| Model | Fine Macro-AUPRC | Fine Micro-AUPRC | Coarse Macro-AUPRC | Coarse Micro-AUPRC |
| ------------------------- | ---------------- | ---------------- | ------------------ | ------------------ |
| ConvNeXt_GAP (Baseline)   | 0.2940           | 0.5376           | 0.5119             | 0.6698             |
| ConvNeXt_GMP              | 0.2811           | 0.5270           | 0.4957             | 0.6480             |
| ConvNeXt_GAPGMP           | 0.2768           | 0.5269           | 0.4909             | 0.6540             |
| ConvNeXt_SplitBand_GAP    | 0.2994           | 0.5854           | 0.5110             | 0.7102             |
| ConvNeXt_SplitBand_GMP    | 0.2952           | 0.5668           | 0.5069             | 0.6947             |
| **ConvNeXt_SplitBand_GAPGMP** | **0.3105**   | **0.5985**       | **0.5287**         | **0.7184**         |

## Architecture Variants
| Parameter / Setting   | Baseline (GAP/GMP) | Dual-Pooling (GAPGMP) | SplitBand Dual-Pooling |
| --------------------- | ------------------- | --------------------- | ---------------------- |
| Pooling               | GAP or GMP          | GAP + GMP fused       | GAP + GMP low/high-band independently |
| Frequency splitting   | None                | None                  | Splits feature map at mid-frequency |
| Pooled feature dim    | 512                 | 1024                  | 2048 |
| Pool projection       | None                | Linear(1024 → 512)    | Linear(2048 → 512) |
| Classifier            | 512 → 256 → 23      | 512 → 256 → 23        | 512 → 256 → 23 |

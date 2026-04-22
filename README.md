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


## Evaluation
| Model                     | Fine Macro-AUPRC | Fine Micro-AUPRC | Fine Macro-AUC | Coarse Macro-AUPRC | Coarse Micro-AUPRC | Coarse Macro-AUC |
| ------------------------- | ---------------- | ---------------- | -------------- | ------------------ | ------------------ | ---------------- |
| ConvNeXt_GAP              | 0.2928           | 0.5379           | 0.7204         | 0.5123             | 0.6650             | 0.7416           |
| ConvNeXt_GAPGMP           | 0.2821           | 0.5572           | 0.7425         | 0.4865             | 0.6816             | 0.7517           |
| ConvNeXt_SplitBand_GAPGMP | 0.3246           | 0.5877           | 0.7641         | 0.5366             | 0.7078             | 0.7735           |

## Architecture Variants
| Parameter / Setting   | ConvNeXt_GAP                | ConvNeXt_GAPGMP                                 | ConvNeXt_SplitBand_GAPGMP                          |
| --------------------- | --------------------------- | ----------------------------------------------- | -------------------------------------------------- |
| Pooling               | Global Average Pooling only | GAP + GMP fused                                 | GAP + GMP low-band and high-band separately        |
| Frequency splitting   | None                        | None                                            | Splits feature map at mid-frequency before pooling |
| Pooled feature dim    | 512                         | 512 + 512 → projected to 512                    | 512×4 → projected to 512                           |
| Pool projection       | None                        | Linear(1024 → 512) + LayerNorm + GELU + Dropout | Linear(2048 → 512) + LayerNorm + GELU + Dropout    |
| Classifier            | 512 → 256 → 23              | 512 → 256 → 23                                  | 512 → 256 → 23                                     |

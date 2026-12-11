"""
Baburao 2.0 Neural Architecture Package.
Contains custom PyTorch Deep Learning modules across all 5 neural families:
- 1D-CNN & 2D-CNN (CharCNN, UIRegionCNN, SpeakerTDNN, WakeWordConvGRU)
- RNN / GRU / BiGRU (DualHeadDesktopNLU sequence tagger, StreamingVAD_RNN, WakeWordConvGRU)
- RvNN / Tree-LSTM (BinaryTreeLSTMCell & MathASTRecursiveNet)
- FNN / MLP (MetaRouterFNN, SemanticRerankerFNN, ProactiveHealthFNN, VisualGroundingFNN)
- Transformer (DualHeadDesktopNLU Encoder, Local SLM / Multi-provider Decoder integration)
"""

import os

NEURAL_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(NEURAL_DIR, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

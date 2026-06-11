# Multilingual Natural Language Inference (NLI) Optimization Pipeline

## 🎯 Project Overview
This project builds a production-ready deep learning system that reads pairs of sentences across 15 different languages (including English, Hindi, Arabic, and French) and classifies their logical relationship into Entailment, Neutral, or Contradiction. 

The primary engineering focus was **Performance Optimization**, converting a heavy transformer setup into an efficient pipeline for consumer GPU hardware.

## 🚀 Key Engineering Achievements
* **Advanced Multilingual Modeling**: Fine-tuned XLM-RoBERTa across 15 distinct languages, achieving a **69.81% public leaderboard score** on Kaggle.
* **Smart Dynamic Padding**: Replaced static sequence padding with a custom Data Collator that shrinks batch lengths to fit the longest sentence only. This eliminated millions of calculations on empty tokens and cut runtime.
* **Hardware-Accelerated Precision (AMP)**: Integrated PyTorch Automatic Mixed Precision to run matrix math at 16-bit (FP16), cutting GPU memory footprints in half and leveraging RTX Tensor Cores.
* **Training Stability Control**: Implemented a linear learning rate warmup schedule, layer-specific weight decay filters, and gradient clipping safety nets to prevent model forgetting and guarantee smooth convergence.
* **Slashed Runtime Overhead**: Reduced iteration costs from **2.49s/it down to 1.80s/it**, saving roughly 7 minutes off every training epoch.

## 📁 Repository Structure
* `config/`: Central YAML parameters for reproducibility.
* `data/raw/`: Untracked raw data folder (holds Kaggle datasets).
* `src/data_loader.py`: Handles token mapping and dynamic batch batching operations.
* `src/model.py`: Transformer layer mapping and sentence meaning pooling logic.
* `src/trainer.py`: Hardware-accelerated training execution engine blocks.
* `main.py`: Core orchestration script for experiment tuning.

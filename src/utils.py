import os
import random
import torch
import numpy as np
import pandas as pd
import yaml
import datetime


def seed_everything(seed=42):
    """
    Forces deterministic behavior across random, numpy, and PyTorch.
    Ensures absolute experiment reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def load_config(config_path="config/config.yaml"):
    """
    Loads hyperparameter and path parameters from the central YAML file.
    """
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config


def log_experiment(
    model_name,
    epochs,
    max_len,
    batch_size,
    val_acc,
    seconds_per_it,
    log_path="outputs/logs/experiment_ledger.csv",
):
    """
    Automatically tracks and appends experiment runs to a centralized ledger file.
    Creates the tracking ledger spreadsheet if it does not exist.
    """
    # Create the logging directory footprint if missing
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Check if we need to write a fresh header row
    file_exists = os.path.exists(log_path)

    # Calculate total estimated epoch runtime minutes for tracking
    est_epoch_mins = (606 * seconds_per_it) / 60

    log_data = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "epochs": epochs,
        "max_len": max_len,
        "batch_size": batch_size,
        "best_val_accuracy": round(float(val_acc), 4),
        "seconds_per_it": round(seconds_per_it, 2),
        "est_epoch_runtime_mins": round(est_epoch_mins, 2),
    }

    df = pd.DataFrame([log_data])

    # Append the metrics row directly to the master ledger file
    df.to_csv(log_path, mode="a", header=not file_exists, index=False)
    print(f"\n[SYSTEM] Run successfully documented inside central ledger: {log_path}")

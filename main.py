import os
import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW

# Import our custom modular pipeline blocks
from src.utils import seed_everything, load_config
from src.data_loader import create_data_loader
from src.model import MultilingualNLIClassifier
from src.trainer import train_epoch, eval_model


def run_pipeline():
    # 1. Load configuration and lock random seeds
    print("[1/6] Loading configurations and locking seeds...")
    config = load_config()
    seed_everything(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using computing hardware device: {device}")

    # 2. Prepare the datasets
    print("[2/6] Loading data and building evaluation splits...")
    full_df = pd.read_csv(config["raw_data_path"])

    train_df, val_df = train_test_split(
        full_df, test_size=0.2, random_state=config["seed"], stratify=full_df["label"]
    )
    print(
        f"Training subset rows: {len(train_df)} | Validation subset rows: {len(val_df)}"
    )

    # 3. Initialize Tokenizer and DataLoaders
    print("[3/6] Initializing tokenizer and formatting batch streams...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    train_loader = create_data_loader(
        train_df, tokenizer, config["max_len"], config["batch_size"], shuffle=True
    )
    val_loader = create_data_loader(
        val_df, tokenizer, config["max_len"], config["batch_size"], shuffle=False
    )

    # 4. Instantiate Model Architecture
    print("[4/6] Instantiating neural network backbone layers...")
    model = MultilingualNLIClassifier(model_name=config["model_name"], num_classes=3)
    model = model.to(device)

    # 5. Advanced Optimization: Layer-Specific Weight Decay
    # We apply weight decay to weights, but skip it for biases and LayerNorm parameters
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": float(config.get("weight_decay", 0.01)),
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=float(config["learning_rate"]))

    # Calculate exact total training steps for the scheduler
    num_training_steps = len(train_loader) * config["epochs"]
    num_warmup_steps = int(num_training_steps * config.get("warmup_ratio", 0.1))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    loss_fn = nn.CrossEntropyLoss().to(device)

    # 6. Execute Training Loop
    print("[5/6] Starting model training execution...")
    best_accuracy = 0.0
    os.makedirs(config["model_output_dir"], exist_ok=True)

    for epoch in range(config["epochs"]):
        print(f"\n--- Epoch {epoch + 1} of {config['epochs']} ---")

        # UPDATED: Added scheduler parameter here
        train_acc, train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, loss_fn, device
        )
        print(
            f"Training Results   | Loss: {train_loss:.4f} | Accuracy: {train_acc:.4f}"
        )

        # REMOVED: scheduler.step() from here

        val_acc, val_loss = eval_model(model, val_loader, loss_fn, device)
        print(f"Validation Results | Loss: {val_loss:.4f} | Accuracy: {val_acc:.4f}")

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            checkpoint_path = os.path.join(
                config["model_output_dir"], "best_tuned_model.bin"
            )
            torch.save(model.state_dict(), checkpoint_path)
            print(
                f"New validation milestone achieved! Model saved to {checkpoint_path}"
            )

    print("\n[6/6] Pipeline execution completed successfully!")
    print(f"Best Tuned Validation Accuracy achieved: {best_accuracy:.4f}")


if __name__ == "__main__":
    run_pipeline()

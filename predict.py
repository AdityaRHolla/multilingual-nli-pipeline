import os
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

# Import our modular pipeline blocks
from src.utils import load_config
from src.data_loader import create_data_loader
from src.model import MultilingualNLIClassifier


def run_prediction():
    print("[1/4] Loading configurations and test data...")
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load raw Kaggle test rows
    if not os.path.exists(config["test_data_path"]):
        raise FileNotFoundError(f"Missing test data at: {config['test_data_path']}")
    test_df = pd.read_csv(config["test_data_path"])
    print(f"Test dataset loaded successfully! Total rows to predict: {len(test_df)}")

    print("[2/4] Formatting inference token data streams...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    # Use our optimized loader with shuffle=False and is_test=True
    test_loader = create_data_loader(
        test_df,
        tokenizer,
        config["max_len"],
        config["batch_size"],
        is_test=True,
        shuffle=False,
    )

    print("[3/4] Loading trained model weights onto hardware...")
    model = MultilingualNLIClassifier(model_name=config["model_name"], num_classes=3)

    checkpoint_path = os.path.join(config["model_output_dir"], "best_tuned_model.bin")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Trained model checkpoint missing at: {checkpoint_path}"
        )

    # Load the weights we saved during training
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    print("[4/4] Executing batch inference loop...")
    all_predictions = []

    # Freeze gradients to ensure maximum speed and minimum memory footprints
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference Batches"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.amp.autocast("cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)

            # Pick the class index with the highest probability score
            _, preds = torch.max(logits, dim=1)
            all_predictions.extend(preds.cpu().numpy())

    # Build the official Kaggle submission dataframe
    submission_df = pd.DataFrame({"id": test_df["id"], "prediction": all_predictions})

    # Save the output file directly to our root directory
    submission_path = "submission.csv"
    submission_df.to_csv(submission_path, index=False)
    print(f"\n[SUCCESS] Submission file generated flawlessly at: {submission_path}")
    print(submission_df.head())


if __name__ == "__main__":
    run_prediction()

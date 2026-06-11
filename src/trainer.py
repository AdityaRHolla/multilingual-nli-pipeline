import torch
# import torch.nn as nn
from tqdm import tqdm


def train_epoch(model, data_loader, optimizer, scheduler, loss_fn, device):
    """
    Runs a single training epoch with AMP, Gradient Clipping, and Batch-Level Scheduling.
    """
    model.train()
    total_loss = 0
    correct_predictions = 0
    scaler = torch.amp.GradScaler("cuda")

    for batch in tqdm(data_loader, desc="Training Batches"):
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast("cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(logits, labels)

        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        total_loss += loss.item()

        scaler.scale(loss).backward()

        # Unscale and clip gradients safely
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()

        # FIXED: Step the scheduler forward after every single batch
        scheduler.step()

    return correct_predictions.double() / len(data_loader.dataset), total_loss / len(
        data_loader
    )


def eval_model(model, data_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    correct_predictions = 0

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Validation Batches"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(logits, labels)

            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            total_loss += loss.item()

    return correct_predictions.double() / len(data_loader.dataset), total_loss / len(
        data_loader
    )

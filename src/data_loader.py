import torch
from torch.utils.data import Dataset, DataLoader


class NLIDataset(Dataset):
    """
    Custom PyTorch Dataset for Multilingual NLI.
    Extracts raw text pairs without applying hardcoded static padding.
    """

    def __init__(self, df, tokenizer, max_len=128, is_test=False):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        premise = str(self.df.loc[index, "premise"])
        hypothesis = str(self.df.loc[index, "hypothesis"])

        # Notice padding=False. The collator handles padding dynamically.
        encoding = self.tokenizer(
            premise,
            hypothesis,
            add_special_tokens=True,
            max_length=self.max_len,
            padding=False,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
        }

        if not self.is_test:
            item["labels"] = torch.tensor(self.df.loc[index, "label"], dtype=torch.long)

        return item


class SmartDynamicCollator:
    """
    Dynamic Padding Collator.
    Pads each batch to the length of its longest sequence only.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        input_ids = [item["input_ids"] for item in batch]
        attention_mask = [item["attention_mask"] for item in batch]

        # Dynamically pad the inputs to match the longest item in this batch
        padded_inputs = self.tokenizer.pad(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            padding=True,
            return_tensors="pt",
        )

        output_batch = {
            "input_ids": padded_inputs["input_ids"],
            "attention_mask": padded_inputs["attention_mask"],
        }

        # FIXED: Checks the first dictionary item inside the batch list
        if "labels" in batch[0]:
            output_batch["labels"] = torch.stack([item["labels"] for item in batch])

        return output_batch


def create_data_loader(
    df, tokenizer, max_len, batch_size, is_test=False, shuffle=False
):
    dataset = NLIDataset(df=df, tokenizer=tokenizer, max_len=max_len, is_test=is_test)
    collator = SmartDynamicCollator(tokenizer)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,  # Connects our smart padding engine
        num_workers=0,
    )

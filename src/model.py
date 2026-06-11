# import torch
import torch.nn as nn
from transformers import AutoModel


class MultilingualNLIClassifier(nn.Module):
    """
    Custom Deep Learning Model for Multilingual NLI.
    Extracts custom token pools from the XLM-RoBERTa hidden states.
    """

    def __init__(self, model_name, num_classes=3, dropout_rate=0.3):
        super(MultilingualNLIClassifier, self).__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        hidden_size = self.transformer.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)

        # XLM-RoBERTa Fix: Manually extract the first embedding vector ([CLS] token)
        cls_representation = outputs.last_hidden_state[:, 0, :]

        x = self.dropout(cls_representation)
        logits = self.classifier(x)
        return logits

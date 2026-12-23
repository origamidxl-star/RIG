"""Score diagnostic labels with the CT-RATE RadBERT classifier."""

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.data import CTRG, DISEASES


@torch.inference_mode()
def classify(reports, checkpoint, base, device):
    tokenizer = AutoTokenizer.from_pretrained(base, do_lower_case=True)
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(base))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict({
        name.removeprefix("model."): value for name, value in state.items()
        if name.startswith("model.") and name != "model.embeddings.position_ids"
    })
    encoder.eval().to(device)
    weight = state["classifier.weight"].to(device)
    bias = state["classifier.bias"].to(device)
    labels = []
    for start in range(0, len(reports), 16):
        batch = tokenizer(reports[start:start + 16], max_length=512, padding="max_length",
                          truncation=True, return_tensors="pt").to(device)
        pooled = encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask).pooler_output
        labels.append((torch.nn.functional.linear(pooled, weight, bias) >= 0).cpu().numpy())
    return np.concatenate(labels)


def clinical_metrics(dataset, rows, reports, checkpoint, base, device):
    if dataset == "ctrg":
        references = [f"{row['report']} {row['impression'] or ''}" for row in rows]
        columns = [DISEASES.index(name) for name in CTRG["labels"]]
        labels = classify(reports + references, checkpoint, base, device)[:, columns]
        predicted, target = np.split(labels, 2)
        axis, eps = 1, 1e-6
    else:
        predicted = classify(reports, checkpoint, base, device)
        target = np.asarray([row["labels"] for row in rows], dtype=bool)
        axis, eps = 0, 1e-12

    tp = (target & predicted).sum(axis)
    fp = (~target & predicted).sum(axis)
    fn = (target & ~predicted).sum(axis)
    # CRG pools all decisions across cases and categories.
    u = (target.size - target.sum()) / 2
    score = u / target.sum() * (tp - fn).sum() - fp.sum()
    return {
        "Precision": (tp / (tp + fp + eps)).mean(),
        "Recall": (tp / (tp + fn + eps)).mean(),
        "F1": (tp / (tp + (fp + fn) / 2 + eps)).mean(),
        "CRG": u / (2 * u - score),
    }

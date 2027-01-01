"""Optional token-classification experiments with pretrained encoders."""
from pathlib import Path
import random
from .core import LABELS, bio, decode, score
from .experiment import split

CHECKPOINTS = {"dziribert": "alger-ia/dziribert",
               "xlmr": "FacebookAI/xlm-roberta-base"}
TAGS = ["O"] + [f"{p}-{label}" for label in LABELS for p in ("B", "I")]


def train_transformer(records, name, output, epochs=3, batch_size=8, seed=42, device="auto"):
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    from torch.utils.data import DataLoader

    random.seed(seed)
    torch.manual_seed(seed)
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    parts = split(records, seed)
    checkpoint = CHECKPOINTS[name]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for word alignment")
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)),
        label2id={t:i for i,t in enumerate(TAGS)}).to(device)
    def encode(record):
        tokens, tags = bio(record)
        enc = tokenizer([t[0] for t in tokens], is_split_into_words=True,
                        truncation=True, padding="max_length", max_length=96)
        aligned, previous = [], None
        for word_id in enc.word_ids():
            aligned.append(TAGS.index(tags[word_id]) if word_id is not None and word_id != previous else -100)
            previous = word_id
        return {k: torch.tensor(v) for k,v in enc.items()} | {"labels": torch.tensor(aligned)}
    loaders = {}
    for part, rows in parts.items():
        loaders[part] = DataLoader([encode(r) for r in rows], batch_size=batch_size,
                                   shuffle=part=="train",
                                   generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def evaluate(part):
        model.eval()
        predictions = []
        offset = 0
        with torch.no_grad():
            for batch in loaders[part]:
                labels = batch.pop("labels")
                logits = model(**{k:v.to(device) for k,v in batch.items()}).logits
                ids = logits.argmax(-1).cpu()
                for j in range(len(ids)):
                    tags = [TAGS[int(p)] for p,l in zip(ids[j], labels[j]) if int(l) != -100]
                    tokens, _ = bio(parts[part][offset])
                    predictions.append(decode(tokens, tags))
                    offset += 1
        return score(parts[part], predictions)
    best = -1
    history = []
    for epoch in range(epochs):
        model.train()
        for batch in loaders["train"]:
            optimizer.zero_grad()
            loss = model(**{k:v.to(device) for k,v in batch.items()}).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val = evaluate("validation")["micro"]["f1"]
        history.append(val)
        print(f"epoch {epoch+1} validation F1 {val:.4f}", flush=True)
        if val > best:
            best = val
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
    del model
    model = AutoModelForTokenClassification.from_pretrained(output).to(device)
    return {"model": name, "checkpoint": checkpoint, "seed": seed, "epochs": epochs,
            "validation_f1_by_epoch": history, "split_sizes": {k:len(v) for k,v in parts.items()},
            "test": evaluate("test"), "max_subtokens": 96}

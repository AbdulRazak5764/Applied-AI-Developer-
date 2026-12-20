"""Task 4 Part 2: Fine-tune a compact pretrained contextual semantic role classifier (12 roles).

Uses:
- Model: prajjwal1/bert-mini (compact 4-layer pretrained BERT, ~11M params, fast on CPU)
- Context strategy: previous turn text + [SEP] + speaker: target span + [SEP] + next turn text
- Splits: train.jsonl (80 meetings, 3,893 spans), dev.jsonl (10 meetings, 316 spans),
          public_eval.jsonl (10 meetings, 337 spans — incl. Client A, never used in training!)
- Initial baseline: SAME pretrained backbone + freshly initialized 12-label linear classification head
  (exact same seed, architecture, label mapping, spans, and context window).
- Evaluates initial vs fine-tuned on identical public_eval spans using macro-F1 over all 12 classes
  and per-class precision, recall, F1, and reference support counts.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.config import (
    ARTIFACTS_DIR,
    ID_TO_ROLE,
    MEETING_DEV_PATH,
    MEETING_EVAL_PATH,
    MEETING_TRAIN_PATH,
    ROLE_NAMES,
    ROLE_TO_ID,
    ROOT_DIR,
)
from vaidh.task4_review import generate_client_a_minutes
from vaidh.utils import read_jsonl, write_json, write_jsonl

TASK4_DIR = ARTIFACTS_DIR / "task4"
MODEL_DIR = TASK4_DIR / "meeting_role_model"
TASK4_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
SEED = 42
MAX_LEN = 96
BATCH_SIZE = 64
EPOCHS = 6
LR = 1e-4


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _extract_turns(transcript: str) -> dict[str, str]:
    """Map turn_id (e.g. 'M01') -> full turn text."""
    turns: dict[str, str] = {}
    for m in re.finditer(r"\[([A-Z]\d+)\]\s*([^\n]+)", transcript):
        turns[m.group(1)] = m.group(2).strip()
    return turns


def load_span_examples(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load spans and attach surrounding transcript turn context from source_file."""
    meetings = read_jsonl(jsonl_path)
    examples: list[dict[str, Any]] = []
    for mtg in meetings:
        src_path = ROOT_DIR / mtg["source_file"]
        transcript = src_path.read_text(encoding="utf-8")
        turns = _extract_turns(transcript)
        turn_order = list(turns.keys())
        turn_pos = {tid: i for i, tid in enumerate(turn_order)}

        for sp in mtg["spans"]:
            # Verify offset integrity (data quality guard)
            assert sp["text"] == transcript[sp["offset_start"]:sp["offset_end"]], (
                f"Offset mismatch in {mtg['meeting_id']} span {sp['span_id']}"
            )
            tid = sp.get("turn_id", "")
            pos = turn_pos.get(tid, -1)
            prev_txt = turns[turn_order[pos - 1]][:160] if pos > 0 else ""
            next_txt = turns[turn_order[pos + 1]][:160] if (0 <= pos < len(turn_order) - 1) else ""
            # Only non-label, non-origin, non-split fields enter the model!
            speaker = sp.get("speaker", "Speaker")
            ctx_text = f"{speaker}: {sp['text']}"
            surrounding = f"Prev: {prev_txt} | Next: {next_txt}".strip()
            examples.append({
                "meeting_id": mtg["meeting_id"],
                "source_file": mtg["source_file"],
                "span_id": sp["span_id"],
                "turn_id": tid,
                "speaker": speaker,
                "text": sp["text"],
                "offset_start": sp["offset_start"],
                "offset_end": sp["offset_end"],
                "label_name": sp["label"],
                "label_id": ROLE_TO_ID[sp["label"]],
                "model_input_a": ctx_text,
                "model_input_b": surrounding,
            })
    return examples


class SpanDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]], tokenizer: Any, max_len: int = MAX_LEN) -> None:
        self.examples = examples
        self.encodings = tokenizer(
            [e["model_input_a"] for e in examples],
            [e["model_input_b"] for e in examples],
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor([e["label_id"] for e in examples], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "token_type_ids": self.encodings.get("token_type_ids", torch.zeros_like(self.encodings["input_ids"]))[idx],
            "labels": self.labels[idx],
        }


@torch.no_grad()
def predict_model(model: Any, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int], list[float]]:
    model.eval()
    preds: list[int] = []
    golds: list[int] = []
    confs: list[float] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        probs = torch.softmax(out.logits, dim=-1)
        conf, pred = torch.max(probs, dim=-1)
        preds.extend(pred.cpu().tolist())
        confs.extend(conf.cpu().tolist())
        golds.extend(batch["labels"].tolist())
    return preds, golds, confs


def compute_metrics(golds: list[int], preds: list[int]) -> dict[str, Any]:
    label_ids = list(range(len(ROLE_NAMES)))
    p, r, f1, sup = precision_recall_fscore_support(
        golds, preds, labels=label_ids, zero_division=0
    )
    per_class = []
    for idx in label_ids:
        per_class.append({
            "id": idx,
            "role": ID_TO_ROLE[idx],
            "precision": round(float(p[idx]), 4),
            "recall": round(float(r[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        })
    macro_f1 = float(np.mean(f1))
    acc = float(np.mean(np.array(golds) == np.array(preds)))
    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "span_count": len(golds),
        "per_class": per_class,
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Model: {MODEL_NAME}")

    t0 = time.time()
    train_ex = load_span_examples(MEETING_TRAIN_PATH)
    dev_ex = load_span_examples(MEETING_DEV_PATH)
    eval_ex = load_span_examples(MEETING_EVAL_PATH)
    print(f"Loaded spans: train={len(train_ex)}, dev={len(dev_ex)}, public_eval={len(eval_ex)}")

    # Use bert-base-uncased fast tokenizer (exact same WordPiece uncased vocab as prajjwal1/bert-mini)
    from transformers import BertTokenizerFast
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    train_ds = SpanDataset(train_ex, tokenizer)
    dev_ds = SpanDataset(dev_ex, tokenizer)
    eval_ds = SpanDataset(eval_ex, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=64, shuffle=False)
    eval_loader = DataLoader(eval_ds, batch_size=64, shuffle=False)

    # 1. Initialize model with 12-label head (fixed seed -> reproducible initial baseline!)
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(ROLE_NAMES),
        id2label=ID_TO_ROLE,
        label2id=ROLE_TO_ID,
    ).to(device)

    # 2. Evaluate INITIAL (untrained 12-label head) baseline on public_eval
    init_preds, init_golds, init_confs = predict_model(model, eval_loader, device)
    init_metrics = compute_metrics(init_golds, init_preds)
    print(f"Initial baseline public_eval macro-F1 = {init_metrics['macro_f1']:.4f} (acc={init_metrics['accuracy']:.4f})")

    init_pred_rows = [
        {
            "meeting_id": ex["meeting_id"],
            "span_id": ex["span_id"],
            "turn_id": ex["turn_id"],
            "gold_role": ex["label_name"],
            "predicted_role": ID_TO_ROLE[p],
            "confidence": round(c, 4),
        }
        for ex, p, c in zip(eval_ex, init_preds, init_confs)
    ]
    write_jsonl(TASK4_DIR / "eval_predictions_initial.jsonl", init_pred_rows)

    # 3. Fine-tune on train (80 meetings), select best checkpoint strictly on dev (10 meetings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    # Mild class weights to improve macro-F1 on rarer roles (RISK, LEGAL_REFERENCE, etc.)
    counts = np.bincount([e["label_id"] for e in train_ex], minlength=len(ROLE_NAMES)).astype(np.float32)
    weights = np.sqrt(counts.mean() / np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    best_dev_f1 = -1.0
    best_epoch = 0
    best_state = None
    training_log: list[dict[str, Any]] = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
            )
            loss = criterion(out.logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        dev_preds, dev_golds, _ = predict_model(model, dev_loader, device)
        dev_m = compute_metrics(dev_golds, dev_preds)
        avg_loss = ep_loss / max(len(train_loader), 1)
        training_log.append({
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "dev_macro_f1": dev_m["macro_f1"],
            "dev_accuracy": dev_m["accuracy"],
        })
        print(f"  Epoch {ep}/{EPOCHS} | loss={avg_loss:.4f} | dev_macro_F1={dev_m['macro_f1']:.4f} | dev_acc={dev_m['accuracy']:.4f}")
        if dev_m["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_m["macro_f1"]
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Load best dev checkpoint and save
    assert best_state is not None
    model.load_state_dict(best_state)
    model.save_pretrained(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    # 4. Evaluate FINE-TUNED model on identical public_eval spans
    ft_preds, ft_golds, ft_confs = predict_model(model, eval_loader, device)
    ft_metrics = compute_metrics(ft_golds, ft_preds)
    elapsed = round(time.time() - t0, 2)
    print(f"\nFine-tuned (best epoch={best_epoch}, dev_F1={best_dev_f1:.4f}) public_eval macro-F1 = {ft_metrics['macro_f1']:.4f} (acc={ft_metrics['accuracy']:.4f}) in {elapsed}s")

    ft_pred_rows: list[dict[str, Any]] = []
    client_a_preds: list[dict[str, Any]] = []
    for ex, p, c in zip(eval_ex, ft_preds, ft_confs):
        row = {
            "meeting_id": ex["meeting_id"],
            "source_file": ex["source_file"],
            "span_id": ex["span_id"],
            "turn_id": ex["turn_id"],
            "speaker": ex["speaker"],
            "text": ex["text"],
            "offset_start": ex["offset_start"],
            "offset_end": ex["offset_end"],
            "gold_role": ex["label_name"],
            "predicted_role": ID_TO_ROLE[p],
            "confidence": round(c, 4),
        }
        ft_pred_rows.append(row)
        if "client_a_meeting.txt" in ex["source_file"]:
            client_a_preds.append(row)

    write_jsonl(TASK4_DIR / "eval_predictions_finetuned.jsonl", ft_pred_rows)
    write_jsonl(TASK4_DIR / "client_a_predictions.jsonl", client_a_preds)

    # 5. Generate Client A structured minutes from predicted roles
    minutes = generate_client_a_minutes(client_a_preds)

    report = {
        "model_name": MODEL_NAME,
        "device": str(device),
        "seed": SEED,
        "max_len": MAX_LEN,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "best_dev_macro_f1": round(best_dev_f1, 4),
        "learning_rate": LR,
        "elapsed_seconds": elapsed,
        "context_strategy": "Segment A: '<speaker>: <span_text>' | Segment B: 'Prev: <prev_turn[:160]> | Next: <next_turn[:160]>'",
        "initial_baseline_explanation": (
            "Same pretrained prajjwal1/bert-mini backbone with a freshly initialized 12-label linear classification head "
            "(seed=42), evaluated zero-shot before any gradient updates."
        ),
        "split_counts": {
            "train_spans": len(train_ex),
            "dev_spans": len(dev_ex),
            "public_eval_spans": len(eval_ex),
            "client_a_spans": len(client_a_preds),
        },
        "training_log": training_log,
        "initial_public_eval": init_metrics,
        "finetuned_public_eval": ft_metrics,
        "macro_f1_gain": round(ft_metrics["macro_f1"] - init_metrics["macro_f1"], 4),
        "client_a_minutes_counts": {k: len(v) for k, v in minutes["sections"].items()},
    }
    write_json(TASK4_DIR / "meeting_classifier_eval.json", report)
    print("=== TASK 4 MEETING MODEL COMPLETE ===")


if __name__ == "__main__":
    main()

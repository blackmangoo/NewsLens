"""
NewsLens — BERT Fine-Tuning Script for AG News Classification
==============================================================
Fine-tunes `bert-base-uncased` on the AG News dataset to classify
news headlines into 4 categories: World, Sports, Business, Sci/Tech.

Usage:
    python train.py

Output:
    - Trained model saved to ./newslens-bert-agnews/
    - Evaluation metrics printed to console
"""

import os
import json
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
MODEL_NAME = "bert-base-uncased"
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "newslens-bert-agnews"))
MAX_LENGTH = 128
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01
SEED = 42

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

# ──────────────────────────────────────────────────────────────
# 1. Load & Preprocess Dataset
# ──────────────────────────────────────────────────────────────
print("=" * 60)
print("📰 NewsLens — BERT Fine-Tuning Pipeline")
print("=" * 60)

print("\n[1/5] Loading AG News dataset from Hugging Face...")
dataset = load_dataset("ag_news")

print(f"  ✓ Train samples: {len(dataset['train']):,}")
print(f"  ✓ Test samples:  {len(dataset['test']):,}")
print(f"  ✓ Labels: {LABEL_NAMES}")

# Show class distribution
print("\n  Class Distribution (Train):")
train_labels = dataset["train"]["label"]
for i, name in enumerate(LABEL_NAMES):
    count = train_labels.count(i)
    print(f"    {name}: {count:,} ({count / len(train_labels) * 100:.1f}%)")

# ──────────────────────────────────────────────────────────────
# 2. Tokenization
# ──────────────────────────────────────────────────────────────
print("\n[2/5] Tokenizing dataset...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_function(examples):
    """Tokenize text with padding and truncation."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )


tokenized_dataset = dataset.map(tokenize_function, batched=True, desc="Tokenizing")
tokenized_dataset = tokenized_dataset.remove_columns(["text"])
tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
tokenized_dataset.set_format("torch")

# Create a small validation split from train
split = tokenized_dataset["train"].train_test_split(test_size=0.1, seed=SEED)
train_dataset = split["train"]
val_dataset = split["test"]
test_dataset = tokenized_dataset["test"]

print(f"  ✓ Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Test: {len(test_dataset):,}")

# ──────────────────────────────────────────────────────────────
# 3. Model Setup
# ──────────────────────────────────────────────────────────────
print("\n[3/5] Loading BERT model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABEL_NAMES),
    id2label={i: name for i, name in enumerate(LABEL_NAMES)},
    label2id={name: i for i, name in enumerate(LABEL_NAMES)},
)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  ✓ Total params:     {total_params:,}")
print(f"  ✓ Trainable params: {trainable_params:,}")


# ──────────────────────────────────────────────────────────────
# 4. Training
# ──────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    """Compute accuracy and macro F1 for evaluation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")
    return {"accuracy": acc, "f1": f1}


print(f"\n[4/5] Fine-tuning BERT for {NUM_EPOCHS} epochs...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=100,
    seed=SEED,
    report_to="none",
    fp16=False,  # Set True if GPU supports it
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

trainer.train()

# Save the final model and tokenizer
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"  ✓ Model saved to: {OUTPUT_DIR}")

# ──────────────────────────────────────────────────────────────
# 5. Evaluation
# ──────────────────────────────────────────────────────────────
print("\n[5/5] Evaluating on test set...")
predictions_output = trainer.predict(test_dataset)
preds = np.argmax(predictions_output.predictions, axis=-1)
labels = predictions_output.label_ids

# Metrics
acc = accuracy_score(labels, preds)
f1_macro = f1_score(labels, preds, average="macro")
precision = precision_score(labels, preds, average="macro")
recall = recall_score(labels, preds, average="macro")

print("\n" + "=" * 60)
print("📊 TEST SET RESULTS")
print("=" * 60)
print(f"  Accuracy:        {acc:.4f}")
print(f"  Macro F1-Score:  {f1_macro:.4f}")
print(f"  Macro Precision: {precision:.4f}")
print(f"  Macro Recall:    {recall:.4f}")
print("\n" + "-" * 60)
print("Classification Report:")
print(classification_report(labels, preds, target_names=LABEL_NAMES))

# ──────────────────────────────────────────────────────────────
# 6. Confusion Matrix Visualization
# ──────────────────────────────────────────────────────────────
cm = confusion_matrix(labels, preds)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABEL_NAMES,
    yticklabels=LABEL_NAMES,
    ax=ax,
)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual", fontsize=12)
ax.set_title("NewsLens — Confusion Matrix (Test Set)", fontsize=14, fontweight="bold")
plt.tight_layout()

cm_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "confusion_matrix.png"))
fig.savefig(cm_path, dpi=150)
print(f"\n  ✓ Confusion matrix saved to: {cm_path}")

# Save metrics to JSON for the app
metrics = {
    "accuracy": round(acc, 4),
    "f1_macro": round(f1_macro, 4),
    "precision_macro": round(precision, 4),
    "recall_macro": round(recall, 4),
    "label_names": LABEL_NAMES,
    "model_name": MODEL_NAME,
    "num_epochs": NUM_EPOCHS,
}
metrics_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "metrics.json"))
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"  ✓ Metrics saved to: {metrics_path}")

print("\n" + "=" * 60)
print("✅ Training complete! Run `streamlit run app.py` to launch the UI.")
print("=" * 60)

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train_intent")


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Intent dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info("Loaded %s intent examples", len(df))
    return df


def build_datasets(df: pd.DataFrame):
    train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    train = Dataset.from_pandas(train_df.reset_index(drop=True))
    eval = Dataset.from_pandas(eval_df.reset_index(drop=True))
    return train, eval


def preprocess(batch, tokenizer, text_column: str = "text"):
    return tokenizer(batch[text_column], truncation=True, padding="max_length", max_length=128)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted", zero_division=0)
    acc = accuracy_score(labels, predictions)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train():
    intent_csv = Path("data/intents.csv")
    df = load_dataset(intent_csv)
    labels = sorted(df["label"].unique())
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for label, index in label2id.items()}

    df["label_id"] = df["label"].map(label2id)
    train_ds, eval_ds = build_datasets(df)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = train_ds.map(lambda batch: preprocess(batch, tokenizer), batched=True)
    eval_ds = eval_ds.map(lambda batch: preprocess(batch, tokenizer), batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=str(settings.intent_model_dir),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir="logs",
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting intent classifier training")
    trainer.train()
    logger.info("Training complete, saving model to %s", settings.intent_model_dir)
    trainer.save_model(str(settings.intent_model_dir))

    metrics = trainer.evaluate(eval_ds)
    logger.info("Evaluation metrics: %s", metrics)

    predictions = trainer.predict(eval_ds)
    preds = np.argmax(predictions.predictions, axis=1)
    cm = confusion_matrix(predictions.label_ids, preds)
    logger.info("Confusion matrix:\n%s", cm)

    return metrics, cm


if __name__ == "__main__":
    settings.intent_model_dir.mkdir(parents=True, exist_ok=True)
    train()

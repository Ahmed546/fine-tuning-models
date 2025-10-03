# train_text_classification.py
import argparse
import numpy as np
from datasets import load_dataset, ClassLabel
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, pipeline)
import evaluate
import torch
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--dataset", type=str, default="ag_news")
    parser.add_argument("--output_dir", type=str, default="./ft-agnews")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    args = parser.parse_args()

    # load data
    raw = load_dataset(args.dataset)
    label_list = raw['train'].features['label'].names if isinstance(raw['train'].features['label'], ClassLabel) else None
    num_labels = len(label_list) if label_list else len(set(raw['train']['label']))

    # tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    def preprocess(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=args.max_length)
    tokenized = raw.map(preprocess, batched=True)
    tokenized = tokenized.remove_columns([c for c in tokenized['train'].column_names if c not in ['input_ids','attention_mask','label']])

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=torch.cuda.is_available(),
        push_to_hub=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized['train'],
        eval_dataset=tokenized['test'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(args.output_dir)

    # quick inference demo
    nlp = pipeline("text-classification", model=args.output_dir, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)
    samples = [
        "Stocks rallied today after the company reported strong earnings.",
        "An amazing movie with superb acting and a twist at the end."
    ]
    print("Demo predictions:", nlp(samples))

if __name__ == "__main__":
    main()

import os
import numpy as np
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

from data_loader import load_config, get_data
from preprocessing import preprocess_raw_data
from model_trainer import compute_metrics_builder

def hyperparameters():

    # Load config
    config = load_config()

    task = config["task"]

    # Load dataset + metric
    dataset, metric = get_data()

    # Preprocess dataset
    encoded_dataset, tokenizer = preprocess_raw_data()

    # Number of labels
    num_labels = 3 if task.startswith("mnli") else 1 if task == "stsb" else 2

    # Initialize model
    # Model initialization for hyperparameter search
    def model_init():
        return AutoModelForSequenceClassification.from_pretrained(
            config["model_checkpoint"],
            num_labels=num_labels
        )

    # Metric selection
    metric_name = (
        "pearson"
        if task == "stsb"
        else "matthews_correlation"
        if task == "cola"
        else "accuracy"
    )

    model_name = config["model_checkpoint"].split("/")[-1]

    output_dir = f"{config['model_dir']}/{model_name}-finetuned-{task}-tuning"

    os.makedirs(output_dir, exist_ok=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(config["learning_rate"]),
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        num_train_epochs=config["num_train_epochs"],
        weight_decay=config["weight_decay"],
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
    )

    # Validation split
    validation_key = (
        "validation_mismatched"
        if task == "mnli-mm"
        else "validation_matched"
        if task == "mnli"
        else "validation"
    )

    # Use subset for faster tuning
    train_subset = encoded_dataset["train"].shard(index=1, num_shards=10)

    # Trainer
    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_subset,
        eval_dataset=encoded_dataset[validation_key],
        processing_class=tokenizer,
        compute_metrics=compute_metrics_builder(metric, task),
    )

    # Run hyperparameter search
    best_run = trainer.hyperparameter_search(n_trials=10, direction="maximize")

    print("\nBest Hyperparameters:")
    for key, value in best_run.hyperparameters.items():
        print(f"{key}: {value}")

    return best_run.hyperparameters


if __name__ == "__main__":
    hyperparameters()
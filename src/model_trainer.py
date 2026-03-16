import numpy as np
import os
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from data_loader import load_config, get_data
from preprocessing import preprocess_raw_data
import mlflow
import mlflow.pytorch



def compute_metrics_builder(metric, task):
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if task != "stsb":
            predictions = np.argmax(predictions, axis=1)
        else:
            predictions = predictions[:, 0]
        return metric.compute(predictions=predictions, references=labels)
    return compute_metrics

def train():
    config = load_config()
    task = config['task']
    
    dataset, metric = get_data()
    encoded_dataset, tokenizer = preprocess_raw_data()

    num_labels = 3 if task.startswith("mnli") else 1 if task == "stsb" else 2
    model = AutoModelForSequenceClassification.from_pretrained(config['model_checkpoint'], num_labels=num_labels)

    metric_name = "pearson" if task == "stsb" else "matthews_correlation" if task == "cola" else "accuracy"
    model_name = config['model_checkpoint'].split("/")[-1]
    
    output_dir = f"{config['model_dir']}/{model_name}-finetuned-{task}"
    os.makedirs(output_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(config['learning_rate']),
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['batch_size'],
        num_train_epochs=config['num_train_epochs'],
        weight_decay=config['weight_decay'],
        seed=config['seed'],
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
    )

    validation_key = "validation_mismatched" if task == "mnli-mm" else "validation_matched" if task == "mnli" else "validation"

    trainer = Trainer(
        model,
        args,
        train_dataset=encoded_dataset["train"],
        eval_dataset=encoded_dataset[validation_key],
        processing_class=tokenizer,
        compute_metrics=compute_metrics_builder(metric, task)
    )

    # ---------------- MLflow ----------------
    mlflow.set_tracking_uri(config["mlflow_uri"])    
    mlflow.set_experiment(config["mlflow_experiment"])

    with mlflow.start_run():

        # log hyperparameters
        mlflow.log_param("learning_rate", config["learning_rate"])
        mlflow.log_param("batch_size", config["batch_size"])
        mlflow.log_param("epochs", config["num_train_epochs"])
        mlflow.log_param("weight_decay", config["weight_decay"])
        mlflow.log_param("seed", config["seed"])

        # train
        trainer.train()

        # evaluate
        metrics = trainer.evaluate()

        # log metrics
        mlflow.log_metrics(metrics)

        # save model locally
        best_model_path = f"{config['model_dir']}/best-model"
        trainer.save_model(best_model_path)

        # log + register model
        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name="grammar-model"
        )
    
    
if __name__ == "__main__":
    train()
import yaml
from transformers import AutoTokenizer
from datasets import load_from_disk


# GLUE column mapping
TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mnli-mm": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def preprocess_raw_data():

    # Load config
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    task = config["task"]
    model_checkpoint = config["model_checkpoint"]

    # Load raw dataset from disk
    raw_dataset = load_from_disk(f"data/raw-data/{task}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)

    sentence1_key, sentence2_key = TASK_TO_KEYS[task]

    def tokenize_fn(examples):

        if sentence2_key is None:
            return tokenizer(examples[sentence1_key], truncation=True)

        return tokenizer(
            examples[sentence1_key],
            examples[sentence2_key],
            truncation=True
        )

    # Apply tokenization
    encoded_dataset = raw_dataset.map(tokenize_fn, batched=True)

    # Save processed dataset
    processed_path = f"data/processed-data/{task}"

    encoded_dataset.save_to_disk(processed_path)

    print(f"Preprocessed data saved at: {processed_path}")

    return encoded_dataset, tokenizer


if __name__ == "__main__":
    preprocess_raw_data()
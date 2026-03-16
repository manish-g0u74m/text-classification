import os
import yaml
import evaluate
from datasets import load_dataset, load_from_disk


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_data(config_path="config/config.yaml"):

    config = load_config(config_path)

    task = config["task"]

    local_path = f"data/raw-data/{task}"

    os.makedirs("data/raw-data", exist_ok=True)

    if os.path.exists(local_path):

        print(f"Loading dataset from local path: {local_path}")

        dataset = load_from_disk(local_path)

    else:

        print(f"Dataset not found locally. Downloading {task} from HuggingFace")

        dataset = load_dataset("glue", task)

        dataset.save_to_disk(local_path)

        print(f"Dataset saved at {local_path}")

    actual_task = "mnli" if task == "mnli-mm" else task

    metric = evaluate.load("glue", actual_task)

    return dataset, metric


if __name__ == "__main__":
    dataset, metric = get_data()
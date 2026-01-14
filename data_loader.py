from datasets import load_dataset

def load_data():
    dataset = load_dataset("Tobi-Bueck/customer-support-tickets")
    return dataset["train"]

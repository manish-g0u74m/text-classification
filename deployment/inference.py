from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "models/best-model"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Load trained model
model = AutoModelForSequenceClassification.from_pretrained(model_path)

def predict(sentence):
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1).item()

    return predicted_class


print("Enter a sentence to check grammar (type 'exit' to quit)")

while True:
    sentence = input("\nEnter sentence: ")

    if sentence.lower() == "exit":
        print("Program ended")
        break

    prediction = predict(sentence)

    print("Sentence:", sentence)

    if prediction == 1:
        print("Prediction: Grammatically Correct")
    else:
        print("Prediction: Not Grammatically Correct")
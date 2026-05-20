from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

class SimilarityChecker:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)

    def compute_similarity(self, question1, question2):
        inputs = self.tokenizer(question1, question2, return_tensors='pt', truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # print(f"Logits shape: {outputs.logits.shape}")  # Print the shape of the logits
        similarity_score = torch.sigmoid(outputs.logits)[0].item()  # Use sigmoid for single value output
        return similarity_score

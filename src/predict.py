import os
import torch
from transformers import BertForSequenceClassification, BertTokenizer
from preprocess import clean_text

class FakeNewsPredictor:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model = BertForSequenceClassification.from_pretrained(model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        
    def predict(self, text):
        cleaned_text = clean_text(text)
        
        encoding = self.tokenizer(
            cleaned_text,
            add_special_tokens=True,
            max_length=128,
            return_token_type_ids=False,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
            truncation=True
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probs, dim=1)
            
        return {
            'class': 'Real' if predicted_class.item() == 1 else 'Fake',
            'confidence': confidence.item()
        }

if __name__ == '__main__':
    # A small test if the model exists
    MODEL_PATH = '../models/fake_news_bert'
    if os.path.exists(MODEL_PATH):
        predictor = FakeNewsPredictor(MODEL_PATH)
        sample_text = "The government has announced a new holiday on Friday, stating it will help employee mental health."
        result = predictor.predict(sample_text)
        print(f"Text: {sample_text}")
        print(f"Prediction: {result['class']} (Confidence: {result['confidence']:.4f})")
    else:
        print(f"Model not found at {MODEL_PATH}")

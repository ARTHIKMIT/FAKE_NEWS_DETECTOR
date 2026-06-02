import os
import torch
import pandas as pd
from transformers import BertForSequenceClassification, BertTokenizer
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import FakeNewsDataset
from tqdm import tqdm

def evaluate(model, data_loader, device, n_examples):
    model = model.eval()
    losses = []
    correct_predictions = 0
    predictions = []
    real_labels = []
    
    with torch.no_grad():
        for d in tqdm(data_loader, desc="Evaluating"):
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            losses.append(loss.item())
            
            predictions.extend(preds.cpu().tolist())
            real_labels.extend(labels.cpu().tolist())
            
    return correct_predictions.double() / n_examples, sum(losses) / len(losses), predictions, real_labels

def main():
    MAX_LEN = 128
    BATCH_SIZE = 16
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_PATH = '../models/fake_news_bert'
    TEST_DATA_PATH = '../data/processed/test.csv'
    
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Please run train.py first.")
        return
        
    if not os.path.exists(TEST_DATA_PATH):
        print(f"Test data not found at {TEST_DATA_PATH}. Please run train.py first.")
        return
    
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    print("Loading model and tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model = model.to(DEVICE)
    
    test_dataset = FakeNewsDataset(df_test.content.to_numpy(), df_test.label.to_numpy(), tokenizer, MAX_LEN)
    test_data_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    print("Running evaluation...")
    acc, loss, preds, real_labels = evaluate(model, test_data_loader, DEVICE, len(df_test))
    
    print(f'\nTest Accuracy: {acc:.4f}')
    print('\nClassification Report:')
    print(classification_report(real_labels, preds, target_names=['Fake', 'Real']))
    
    print("Generating confusion matrix plot...")
    cm = confusion_matrix(real_labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    
    os.makedirs('../notebooks', exist_ok=True)
    plt.savefig('../notebooks/confusion_matrix.png')
    print("Confusion matrix saved as notebooks/confusion_matrix.png")

if __name__ == '__main__':
    main()

import os
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from preprocess import load_and_preprocess_data, FakeNewsDataset
from utils import save_model

def train_epoch(model, data_loader, optimizer, device, scheduler, n_examples):
    model = model.train()
    losses = []
    correct_predictions = 0
    
    for d in tqdm(data_loader, desc="Training"):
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
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
    return correct_predictions.double() / n_examples, sum(losses) / len(losses)

def main():
    # Parameters
    MAX_LEN = 128 # Kept small for faster training
    BATCH_SIZE = 16
    EPOCHS = 3
    MODEL_NAME = 'bert-base-uncased'
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {DEVICE}")
    
    # Paths relative to src/
    real_path = '../data/raw/True.csv'
    fake_path = '../data/raw/Fake.csv'
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        print(f"Data not found in {real_path} and {fake_path}.")
        print("Please download the ISOT dataset and place True.csv and Fake.csv in data/raw/")
        return
        
    print("Loading and preprocessing data...")
    df = load_and_preprocess_data(real_path, fake_path)
    
    # Split data: 80% train, 10% val, 10% test
    df_train, df_temp = train_test_split(df, test_size=0.2, random_state=42)
    df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=42)
    
    # Save splits
    os.makedirs('../data/processed', exist_ok=True)
    df_train.to_csv('../data/processed/train.csv', index=False)
    df_val.to_csv('../data/processed/val.csv', index=False)
    df_test.to_csv('../data/processed/test.csv', index=False)
    
    print("Initializing tokenizer and dataset...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    train_dataset = FakeNewsDataset(df_train.content.to_numpy(), df_train.label.to_numpy(), tokenizer, MAX_LEN)
    train_data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print("Initializing model...")
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model = model.to(DEVICE)
    
    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_data_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    
    for epoch in range(EPOCHS):
        print(f'Epoch {epoch + 1}/{EPOCHS}')
        print('-' * 10)
        
        train_acc, train_loss = train_epoch(
            model,
            train_data_loader,
            optimizer,
            DEVICE,
            scheduler,
            len(df_train)
        )
        
        print(f'Train loss: {train_loss:.4f} accuracy: {train_acc:.4f}')
        
    print("Saving model...")
    save_model(model, tokenizer, '../models/fake_news_bert')
    print("Model saved to ../models/fake_news_bert")

if __name__ == '__main__':
    main()

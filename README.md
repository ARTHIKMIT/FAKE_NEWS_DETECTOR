# Fake News Detector

A machine learning project to classify news articles as Real or Fake using a fine-tuned BERT model.

## Project Structure

```text
FAKE_NEWS_DETECTOR/
├── data/
│   ├── raw/ (original CSVs - place True.csv and Fake.csv here)
│   └── processed/ (cleaned data)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_training.ipynb
├── src/
│   ├── preprocess.py (Data loading and cleaning)
│   ├── train.py (Fine-tune BERT model)
│   ├── evaluate.py (Evaluate on test set)
│   ├── predict.py (Inference script)
│   └── utils.py (Helper functions)
├── app/
│   └── streamlit_app.py (Streamlit Web UI)
├── requirements.txt
└── README.md
```

## Setup Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Data:**
   Download the ISOT Fake News Dataset (or similar) and place `True.csv` and `Fake.csv` inside `data/raw/`.

3. **Train the Model:**
   ```bash
   cd src
   python train.py
   ```

4. **Evaluate the Model:**
   ```bash
   cd src
   python evaluate.py
   ```

5. **Run the Web App:**
   ```bash
   streamlit run app/streamlit_app.py
   ```

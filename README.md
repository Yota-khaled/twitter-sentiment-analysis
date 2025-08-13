# Twitter Entity Sentiment Analysis using BERT

## Project Overview

This project performs sentiment analysis on tweets mentioning specific entities, leveraging a pre-trained BERT model (`bert-base-uncased`) fine-tuned for sequence classification. The goal is to classify the sentiment of tweets into different categories with high accuracy.

---

## Dataset

- The dataset contains tweets labeled with sentiment about entities.
- Training and validation CSV files are used:
  - `twitter_training.csv`
  - `twitter_validation.csv`
- Each file includes columns: ID, Entity, Sentiment, and Tweet text.

---

## Data Preprocessing

- Removed null values and cleaned tweets by:
  - Lowercasing text
  - Expanding contractions (e.g., "won't" → "would not")
  - Removing URLs, numbers, and special characters
- Tokenization is done with BERT tokenizer, padding/truncating tweets to a max length of 128 tokens.

---

## Model

- Fine-tuned `bert-base-uncased` model from Hugging Face Transformers for sequence classification.
- Used AdamW optimizer and cross-entropy loss.
- Evaluated using accuracy metric.

---

## Training

- Training for 3 epochs with batch size 16.
- Early stopping and model checkpointing implemented.
- Learning rate scheduling and weight decay used.

---

## Results

- Achieved **Validation Accuracy: ~96%** on the validation set.
- Plots of training and validation loss, as well as validation accuracy, are provided to visualize the training process.

---

## Usage

- To train the model, run the notebook with appropriate dataset paths.
- To use the saved model for prediction, load it from the `./segmentation_analysis_model` directory with the tokenizer.

---

## Requirements

- Python 3.x
- PyTorch
- Transformers (v4.39.3)
- evaluate
- scikit-learn
- nltk
- pandas
- matplotlib
- spacy

---

## Run the Application

```bash
streamlit run app.py
```

---

---

## load Models

Due to file size limitations on GitHub, the trained models are hosted on Google Drive.  
Click the link below to download them:

🔗 [Google Drive - Brain Tumor Models](https://drive.google.com/file/d/1AHXwNLnQfZownOS-a6YNXZPUYPgfOQmO/view?usp=sharing)

---
## Contact

For questions or feedback, please contact [https://www.linkedin.com/in/aya-khaled-860355293?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=ios_app].

---


## Author

Developed by **Aya Khaled Farouk**.

```


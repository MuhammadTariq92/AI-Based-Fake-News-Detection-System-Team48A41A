# AI-Based Fake News Detection System

## Project Overview

The AI-Based Fake News Detection System is a Machine Learning and Natural Language Processing (NLP) application developed using Python and Flask to automatically classify news articles as **Fake** or **Real**.

The system accepts news text in both English and Urdu. Urdu input is automatically translated into English before preprocessing and classification, allowing the application to support multilingual news detection through a unified prediction pipeline.

The application uses TF-IDF (Term Frequency–Inverse Document Frequency) for feature extraction and a Logistic Regression classifier to analyze textual patterns and predict whether a news article is Fake or Real. It also provides prediction confidence scores and explainable results through suspicious keyword detection.

---
N
## Features

- Fake News Detection
- English Language Support
- Urdu Language Support (Automatic Translation)
- TF-IDF Feature Extraction
- Logistic Regression Classification
- Confidence Score
- Suspicious Keyword Detection
- Explainable AI Prediction
- Interactive Dashboard
- Model Evaluation Charts
- Flask Web Interface

---

## System Workflow

1. The user enters news text.
2. Urdu text is translated into English (if required).
3. Text preprocessing is performed.
4. TF-IDF converts the text into numerical feature vectors.
5. Logistic Regression predicts whether the news is Fake or Real.
6. The system calculates the prediction confidence score.
7. Suspicious keywords are detected to provide additional explanation.
8. The prediction result, confidence score, processed text, suspicious keywords and explanation are displayed.

---

## Technologies Used

- Python
- Flask
- Pandas
- Scikit-learn
- Matplotlib
- Deep Translator
- HTML5
- Seaborn
- CSS

---

## Machine Learning Model

Algorithm:
- Logistic Regression

Feature Extraction:
- TF-IDF Vectorizer (7000 Features)

Natural Language Processing:
- Text Cleaning
- Stopword Removal
- Urdu-to-English Translation
- Punctuation Removal
- Lowercase Conversion

Dataset Size:
- 44,955 News Records

Supported Languages:
- English
- Urdu

---

## Evaluation Metrics

The trained model achieved approximately:

- Accuracy: 99%
- Precision: 99%
- Recall: 99%
- F1 Score: 99%

The dashboard also displays:

- Class Distribution
- Performance Metrics
- Confusion Matrix

---

## Project Structure

AI-Based-Fake-News-Detection-System-Team48A41A/

```
app.py
train_model.py
requirements.txt
README.md
AI_LAB_SHORT_REPORT.pdf

dataset/
    news_dataset.csv

model/
    model.pkl
    vectorizer.pkl
    label_map.pkl

screenshots/
    01_home_page.png
    02_fake_news_prediction.png
    03_real_news_prediction.png
    04_fake_new_prediction_urdu.png
    05_real_new_prediction_urdu.png
    06_dashboard.png

templates/
    predict.html
    dashboard.html

static/
    css/
        style.css

    images/
        wallpaper.jpg
        class_distribution.png
        confusion_matrix.png
        performance_metrics.png
        Flowchart.png
```

## Dataset

The original training dataset is not included in this repository because it exceeds GitHub's **100 MB** file size limit.

Download the dataset from the link below:

**Google Drive:**  
[Download Dataset](https://drive.google.com/file/d/1AtRtRvogs-xgBXlGzNvZBIxL7I8XARN0/view?usp=drive_link)

After downloading, place the dataset file in the following directory:

```text
dataset/news_dataset.csv
```

The trained model files (`model.pkl`, `vectorizer.pkl`, and `label_map.pkl`) are already included in the `model/` directory, allowing the application to run without the dataset. The dataset is only required when retraining the machine learning model using `train_model.py`.


---

## Installation


Clone the repository:

```bash
git clone <repository-url>
cd AI-Based-Fake-News-Detection-System-Team48A41A
```


Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Training the Model (Optional)

**Note:** This step is optional. The trained model files are already included in the model/ directory, allowing the application to run directly without retraining.

To retrain the model or experiment with the dataset, run:

```bash
python train_model.py
```

Running the training script generates:

- model.pkl
- vectorizer.pkl
- label_map.pkl
- class_distribution.png
- confusion_matrix.png
- performance_metrics.png

---

## Running the Application

Start the Flask application:

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## Input

Users can enter:

- English news
- Urdu news

The application automatically preprocesses the input before prediction. Urdu news is translated into English before classification, which requires an active internet connection.

---

## Output

The system displays:

- Prediction (Fake or Real)
- Confidence Score
- Original Input Text
- Processed Text
- Suspicious Keywords Detected
- Explanation of Prediction

---

## Limitations

- Urdu input depends on Google Translation.
- Suspicious keyword detection is a rule-based feature used to improve prediction explainability and does not affect the machine learning model's classification.
- Prediction quality depends on the training dataset.

---

## Author & Submission Details

**Name:** Muhammad Tariq  

**Roll No:** 2K23/CSM/92  

**Department:** Institute Of Mathematics And Computer Science  

**Class:** BS (Computer Science) Pre-Medical Fourth Year (Morning)  

**Subject:** Artificial Intelligence  

**Track Option Selected:** Option A: Implement a specific AI/ML feature within your Final Year Project.  

**Submitted To:** Sir Rajesh Kumar  

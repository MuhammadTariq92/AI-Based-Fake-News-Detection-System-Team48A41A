import pandas as pd
import os
import re
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score , recall_score, f1_score


# =================
# MODEL TRAINING
# =================

# Project Paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "news_dataset.csv" 
    )

MODEL_DIR = os.path.join(BASE_DIR, "model")

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "static",
    "images"
)


# Load Dataset

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH, encoding="latin1")

print("Dataset loaded successfully.")

df = df[["text", "label"]]

print("Total records:", len(df))

print("\nFirst 5 Rows of Dataset:\n")
print(df.head())


# Class Distribution Plot

plt.figure(figsize=(6, 4))

df["label"] = df["label"].astype(str)   
df["label"] = df["label"].str.strip()   

df = df[df["label"].isin(["fake", "real"])]

df["label"].value_counts().plot(kind="bar",  color="skyblue",edgecolor="black" )

plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Samples")

plt.xticks(rotation=0)

plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(os.path.join(IMAGE_DIR,"class_distribution.png"))

plt.close()



# Label Encoding
df["label"] = df["label"].map({"fake": 0, "real": 1})


# Text Preprocessing

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]

    return " ".join(words)

print("\nCleaning text...")

df["text"] = df["text"].apply(clean_text)


# Balance Dataset

print("Balancing dataset...")

fake_df = df[df['label'] == 0]
real_df = df[df['label'] == 1]

min_len = min(len(fake_df), len(real_df))

fake_df = fake_df.sample(min_len, random_state=42)
real_df = real_df.sample(min_len, random_state=42)

df = pd.concat([fake_df, real_df]).sample(frac=1, random_state=42)

print("\nBalanced Dataset:")
print(df["label"].value_counts())


# Train/Test Split

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# TF-IDF Feature Extraction

print("\nExtracting TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=7000,
    ngram_range=(1,2),
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# Train Logistic Regression Model

print("Training model...")

model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)

model.fit(X_train_vec, y_train)


#  Model Evaluation

print("\nEvaluating model...")

y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)


print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))



# Performance Metrics Chart

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
scores = [accuracy, precision, recall, f1]

plt.figure(figsize=(6, 4))

bars = plt.bar(
    metrics,
    scores,
    color="#5DADE2",  
    edgecolor="black"
)

plt.ylim(0, 1.1)

plt.title("Model Performance", fontsize=12, fontweight="bold")
plt.ylabel("Score")

plt.grid(axis="y", linestyle="--", alpha=0.5)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.02,                
        f"{height:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

plt.tight_layout()

plt.savefig(os.path.join(IMAGE_DIR, "performance_metrics.png"))

plt.close()




# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")
print(cm)



plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,             
    fmt="d",                
    cmap="Blues",           
    cbar=True,              
    xticklabels=["Fake", "Real"],
    yticklabels=["Fake", "Real"],
    linewidths=0.5,
    linecolor="black"
)


plt.title("Confusion Matrix", fontsize=12, fontweight="bold")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")


plt.tight_layout()

plt.savefig(os.path.join(IMAGE_DIR, "confusion_matrix.png"))

plt.close()


# Save Model Files

pickle.dump(model, open(os.path.join(MODEL_DIR, "model.pkl"),"wb"))

pickle.dump(vectorizer,open(os.path.join(MODEL_DIR,"vectorizer.pkl"),"wb"))

label_map = {0: "fake", 1: "real"}

pickle.dump(label_map,open(os.path.join(MODEL_DIR,"label_map.pkl"),"wb"))

print("\nModel saved successfully.")
print("Vectorizer saved successfully.")
print("Label map saved successfully.")
print("Confusion matrix saved successfully.")

print("\nTraining completed successfully.")
print("All model files and charts have been generated.")
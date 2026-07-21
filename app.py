from flask import Flask, render_template, request
import pickle
import re
import os
from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ==========================================================
# Flask Application

# This application loads the trained machine learning model,
# accepts user input, preprocesses the text, predicts whether
# the news is Fake or Real, and displays the result with
# confidence score and explanation.
# ==========================================================


app = Flask(__name__)


# Project Paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model")

IMAGE_DIR = os.path.join(BASE_DIR,"static","images")


# Load Trained Machine Learning Files

model = pickle.load(open(os.path.join(MODEL_DIR, "model.pkl"),"rb"))

vectorizer = pickle.load(open(os.path.join(MODEL_DIR, "vectorizer.pkl"),"rb"))

label_map = pickle.load(open(os.path.join(MODEL_DIR, "label_map.pkl"),"rb"))



# Dashboard Information

MODEL_INFORMATION = {

    "dataset_size": "44,955 Records",

    "algorithm": "Logistic Regression",

    "feature_extraction": "TF-IDF (7000 Features)",

    "language_support": "English and Urdu",

    "accuracy": "99%",

    "precision": "99%",

    "recall": "99%",

    "f1_score": "99%"
}



# Scam Related Keywords
# Used only for keyword-based explainability.
# These keywords do not affect the machine learning prediction.

SCAM_KEYWORDS = [

    "earn",
    "earning",
    "income",
    "salary",
    "bonus",
    "reward",
    "gift",
    "winner",
    "prize",
    "offer",
    "offer expires",
    "click",
    "verify",
    "bank",
    "account",
    "otp",
    "password",
    "bitcoin",
    "loan",
    "free",
    "win",
    "money",
    "investment",
    "urgent",
    "limited",
    "cash",
    "profit",
    "rich",
    "easy"
]


# Check whether input contains Urdu text

def is_urdu(text):
    return bool(re.search(r'[\u0600-\u06FF]', text))


# Translate Urdu into English.
# Translation is only performed when Urdu is detected.

def translate_text(text):

    if not is_urdu(text):
        return text

    try:

        translated_text = GoogleTranslator(
            source="ur",
            target="en"
        ).translate(text)

        return translated_text

    except Exception:

        return text
    

# Text Preprocessing:
# 1. Remove leading/trailing spaces
# 2. Translate Urdu (if detected)
# 3. Convert text to lowercase
# 4. Remove numbers and special characters
# 5. Remove English stopwords

def preprocess_text(text):

    text = text.strip()

    text = translate_text(text)

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [
        word
        for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    text = " ".join(words)

    return text


# Calculate Keyword Risk Score:

# This function is used only for explainability.
# It identifies suspicious keywords present in the input text.
# The calculated score does NOT affect the machine learning prediction.
# Maximum score is limited to 100.


def calculate_keyword_risk(text):


    score = 0
    detected_keywords = []

    text = text.lower()

    for keyword in SCAM_KEYWORDS:

        if keyword in text:
            score += 10
            detected_keywords.append(keyword)

    return min(score, 100), detected_keywords

# Generate a simple explanation for the prediction.

def generate_explanation(result, confidence, keyword_risk):

    if result.upper() == "REAL":

        explanation = [
            "The text follows patterns commonly found in authentic and reliable news sources.",
            
            f"The model analyzed the content and predicted it as REAL with {confidence}% confidence.",
            
            "Language structure and word usage indicate credible information."
        ]

    else:

        explanation = [
            "The text contains patterns often associated with misleading or fake news content.",
            
            f"The model analyzed the content and predicted it as FAKE with {confidence}% confidence.",
            
            "Certain wording and structure raised reliability concerns."
        ]
    
    if result.upper() == "FAKE" and keyword_risk > 0:

        explanation.append(
        "The system also detected suspicious keywords commonly associated with misleading or scam-related content."
    )


    return explanation


# Home Page

@app.route("/")
def home():

    return render_template("predict.html")


# Prediction Route

@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction = None
    confidence = None
    keyword_risk = None
    detected_keywords = []

    original_text = ""
    processed_text = ""

    explanation = []

    error_message = None

    # Handle prediction request submitted by the user
    if request.method == "POST":

        try:

            original_text = request.form["text"]

            if not original_text.strip():

                error_message = "Please enter some text before making a prediction."

            else:

                processed_text = preprocess_text(original_text)

                vector = vectorizer.transform([processed_text])    # Convert preprocessed text into TF-IDF feature vector

                predicted_label = model.predict(vector)[0]         # Predict whether the news is Fake or Real

                probability = model.predict_proba(vector)[0]       # Calculate prediction confidence

                confidence = round(max(probability) * 100, 2)

                prediction = label_map[predicted_label].upper()

                keyword_risk, detected_keywords = calculate_keyword_risk(processed_text)

            explanation = generate_explanation(
                prediction,
                confidence,
                keyword_risk
)

        except Exception as error:

                print(error)   

                error_message = (
                 "An unexpected error occurred while processing your request. "
                 "Please try again."
            )

    return render_template(

        "predict.html",

        prediction=prediction,

        confidence=confidence,

        keyword_risk=keyword_risk,

        detected_keywords=detected_keywords if prediction == "FAKE" else [],

        original_text=original_text,

        processed_text=processed_text,

        explanation=explanation,

        error_message=error_message
    )

# Dashboard Route

@app.route("/dashboard")
def dashboard():

    return render_template(

        "dashboard.html",

        model_info=MODEL_INFORMATION,

        confusion_matrix="images/confusion_matrix.png",

        class_distribution="images/class_distribution.png",

        performance_chart="images/performance_metrics.png",

        workflow_chart="images/Flowchart.png"
    )


# Run Flask Application

if __name__ == "__main__":

    app.run(
        debug=True
    )
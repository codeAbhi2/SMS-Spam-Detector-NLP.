"""
Project B (NLP): SMS Spam Detector

Teaches a model to tell spam messages from normal ones using TF-IDF text
features. Downloads the real SMS Spam dataset (about 5,500 messages) the first
time you run it. If there is no internet, it falls back to a tiny built-in
sample so the code still runs (accuracy on that is NOT meaningful).

Run:
    pip install scikit-learn pandas matplotlib joblib
    python nlp_spam_detector.py
    python nlp_spam_detector.py "WINNER!! Claim your free prize now"

Outputs: confusion_matrix_spam.png, spam_model.joblib
"""
import io
import sys
import urllib.request
import zipfile

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
]

FALLBACK = [
    ("spam", "WINNER!! You have won a free prize. Call now to claim your cash reward"),
    ("spam", "Congratulations! You've been selected for a free iPhone. Click the link to claim"),
    ("spam", "URGENT! Your account is suspended. Verify your details now to avoid closure"),
    ("spam", "Free entry in our weekly draw. Text WIN to 80085 to get a 500 pound prize"),
    ("spam", "You have a new voicemail. Call 0900 555 1234 now, charged at 1 pound per minute"),
    ("spam", "Get cheap loans today with no credit check. Apply now and receive cash instantly"),
    ("spam", "Claim your free gift voucher worth 1000 now. Limited time offer, click here"),
    ("spam", "Hot singles in your area want to chat. Reply YES for a free trial"),
    ("spam", "Your lottery ticket won 1,000,000. Send your bank details to receive the money"),
    ("spam", "Final notice: you are owed a refund. Claim it today by visiting the link below"),
    ("ham", "Hey, are we still meeting for lunch tomorrow?"),
    ("ham", "I'll be home late tonight, don't wait for dinner"),
    ("ham", "Can you send me the notes from today's class?"),
    ("ham", "Happy birthday! Hope you have an amazing day"),
    ("ham", "Don't forget to buy milk and bread on your way back"),
    ("ham", "The meeting has moved to 3pm, see you in the conference room"),
    ("ham", "Thanks for helping me with the project, I really appreciate it"),
    ("ham", "Did you watch the match last night? It was incredible"),
    ("ham", "Call me when you reach the station and I will come pick you up"),
    ("ham", "I finished the assignment, will submit it before the deadline"),
]


def load_data():
    for url in URLS:
        try:
            raw = urllib.request.urlopen(url, timeout=15).read()
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    name = [n for n in z.namelist() if "SMSSpam" in n][0]
                    text = z.read(name).decode("utf-8", errors="ignore")
            else:
                text = raw.decode("utf-8", errors="ignore")
            df = pd.DataFrame(
                [line.split("\t", 1) for line in text.splitlines() if "\t" in line],
                columns=["label", "text"],
            )
            print(f"Loaded real dataset: {len(df)} messages")
            return df, True
        except Exception as e:  # network blocked, URL changed, etc.
            print(f"Could not download from {url.split('/')[2]} ({type(e).__name__})")
    print("\n!! Using tiny built-in sample. Connect to the internet for the real dataset. !!\n")
    return pd.DataFrame(FALLBACK, columns=["label", "text"]), False


df, is_real = load_data()
df["target"] = (df["label"] == "spam").astype(int)
print(df["label"].value_counts().to_string(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["target"], test_size=0.25, random_state=42, stratify=df["target"]
)

candidates = {
    "Naive Bayes": make_pipeline(TfidfVectorizer(stop_words="english"), MultinomialNB()),
    "Logistic Regression": make_pipeline(
        TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ),
}

best_name, best_model, best_acc = None, None, -1
for name, pipe in candidates.items():
    pipe.fit(X_train, y_train)
    acc = pipe.score(X_test, y_test)
    print(f"{name}: test accuracy = {acc:.3f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, pipe, acc

print(f"\nBest model: {best_name}\n")
preds = best_model.predict(X_test)
print(classification_report(y_test, preds, target_names=["ham (normal)", "spam"], zero_division=0))

ConfusionMatrixDisplay.from_predictions(y_test, preds, display_labels=["ham", "spam"])
plt.title(f"Spam detector - {best_name}")
plt.savefig("confusion_matrix_spam.png", dpi=150, bbox_inches="tight")
joblib.dump(best_model, "spam_model.joblib")

# What words does the model think are spammy? (works for Logistic Regression)
if best_name == "Logistic Regression" and is_real:
    vec, clf = best_model.named_steps["tfidfvectorizer"], best_model.named_steps["logisticregression"]
    words = pd.Series(clf.coef_[0], index=vec.get_feature_names_out()).sort_values()
    print("Top spam words:", ", ".join(words.tail(10).index[::-1]))


def predict(message):
    prob = best_model.predict_proba([message])[0][1]
    return ("SPAM" if prob >= 0.5 else "NOT SPAM"), prob


tests = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
    "Congratulations! You won a free cruise. Call now to claim",
    "Hey, want to grab coffee after class?",
]
print("\nTry it:")
for t in tests:
    label, prob = predict(t)
    print(f"  '{t}' -> {label} (spam probability {prob:.0%})")

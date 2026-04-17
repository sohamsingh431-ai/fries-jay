from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


scam_texts = [
    "Pay a registration fee before joining",
    "Send security deposit to confirm your job",
    "Processing fee required for offer letter",
    "Pay INR 5000 to start work from home",
    "Urgent hiring pay application fee now",
    "Deposit money before training starts",
    "Job confirmed after payment verification",
    "Pay Rs 3000 for document processing",
    "Security amount is mandatory for onboarding",
    "Send fee to receive appointment letter",
    "Pay before joining to activate employee ID",
    "Refundable deposit required for laptop dispatch",
    "Application charge must be paid today",
    "Transfer money for interview confirmation",
    "Offer letter released after payment",
    "You must pay training fee first",
    "Registration amount needed for selection",
    "Immediate job approval after fee payment",
    "Pay courier charges for company laptop",
    "Deposit required to secure your position",
    "Pay verification fee for HR approval",
    "Send payment screenshot to receive joining letter",
    "Mandatory fee required before joining",
    "Processing amount must be paid immediately",
    "Pay money to unlock final job offer",
]

legit_texts = [
    "Your interview is scheduled for tomorrow",
    "Please share your updated resume",
    "We are pleased to offer you the position",
    "Your joining date is next Monday",
    "The HR team will contact you soon",
    "Please complete the background verification form",
    "Your salary details are included in the offer",
    "Welcome to the team",
    "We will send the official appointment letter",
    "Please attend the technical interview online",
    "Your application has been shortlisted",
    "The role includes health insurance benefits",
    "Please review the employment agreement",
    "The company provides a laptop after joining",
    "Your onboarding session starts next week",
    "We need your identity documents for records",
    "The interview panel has selected your profile",
    "Please confirm your availability for discussion",
    "Your training will begin after onboarding",
    "The offer is subject to standard verification",
    "We will share office location details soon",
    "Please sign and return the offer letter",
    "Your manager will introduce the project",
    "The recruitment team appreciates your interest",
    "Final HR discussion is scheduled today",
]

texts = scam_texts + legit_texts
labels = [1] * len(scam_texts) + [0] * len(legit_texts)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression()),
])

model.fit(texts, labels)

model_path = Path(__file__).resolve().parent / "models" / "scam_classifier.pkl"
model_path.parent.mkdir(exist_ok=True)
joblib.dump(model, model_path)

print("Model trained and saved successfully")

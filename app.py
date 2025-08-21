# app.py

import streamlit as st
import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load Data
data_fake = pd.read_csv('Fake.csv')
data_true = pd.read_csv('True.csv')

data_fake['class'] = 0
data_true['class'] = 1

data = pd.concat([data_fake, data_true], axis=0)
data = data.drop(["title", "subject", "date"], axis=1)
data = data.sample(frac=1).reset_index(drop=True)

# Clean Function
def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W"," ",text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    return text

data['text'] = data['text'].apply(wordopt)

x = data['text']
y = data['class']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

# Vectorizer
vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# Models
LR = LogisticRegression()
LR.fit(xv_train, y_train)

# Prediction Function
def output_label(n):
    return "Fake News" if n == 0 else "True News"

def manual_testing(news):
    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_xv_test = vectorization.transform(new_def_test["text"])
    
    pred_LR = LR.predict(new_xv_test)[0]

    return {
        "Logistic Regression": output_label(pred_LR)
    }

# Streamlit UI
st.title("📰 Fake News Prediction System")

user_input = st.text_area("Enter News Article:", "")

if st.button("Check"):
    if user_input.strip() != "":
        predictions = manual_testing(user_input)
        st.subheader("Prediction Results:")
        for model, result in predictions.items():
            st.write(f"**{model}**: {result}")
    else:
        st.warning("Please enter some text first.")
        
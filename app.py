import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load model
prod_files = joblib.load('text_preprocess.pkl')

model = prod_files['model']
tf_idf = prod_files['cat_embeddings']

# NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text preprocessing function
def preprocess_text(text):
    text = text.lower()

    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Tokenization
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Lemmatization
    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)

# Streamlit UI
st.title("📝 Sentiment Analysis App")

st.write("Enter a movie review and predict whether it is Positive or Negative.")

user_input = st.text_area("Enter Review")

if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:

        cleaned_text = preprocess_text(user_input)

        vectorized_text = tf_idf.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]

        if prediction == 1:
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")
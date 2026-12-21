import re

import joblib
import streamlit as st


st.set_page_config(page_title="Sarcasm Detector", page_icon="📰")

CLASS_NAMES = {
    0: "Not Sarcastic",
    1: "Sarcastic",
}


@st.cache_resource
def load_model():
    bundle = joblib.load("sarcasm_model.joblib")
    return bundle["model"], bundle["vectorizer"]


model, vectorizer = load_model()


def clean_headline(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


page = st.sidebar.radio("Navigate", ["Home", "Predict", "Explain", "About"])


if page == "Home":
    st.title("News Headline Sarcasm Detector")
    st.write(
        "Enter a news headline to see whether the model predicts it as "
        "sarcastic or not sarcastic."
    )


elif page == "Predict":
    st.title("Predict")
    headline = st.text_input("Enter a headline")

    if st.button("Predict"):
        if not headline.strip():
            st.warning("Please enter a headline.")
        else:
            features = vectorizer.transform([clean_headline(headline)])
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]

            predicted_name = CLASS_NAMES[int(prediction)]
            predicted_index = list(model.classes_).index(prediction)
            confidence = probabilities[predicted_index]

            st.subheader(f"Prediction: {predicted_name}")
            st.write(f"Confidence: **{confidence:.1%}**")
            st.write("Probability for each class:")

            for label, probability in zip(model.classes_, probabilities):
                st.write(f"- {CLASS_NAMES[int(label)]}: {probability:.1%}")


elif page == "Explain":
    st.title("Explain a Prediction")
    headline = st.text_input("Enter a headline to explain")

    if st.button("Explain"):
        if not headline.strip():
            st.warning("Please enter a headline.")
        else:
            features = vectorizer.transform([clean_headline(headline)])
            prediction = model.predict(features)[0]

            # Logistic Regression coefficients indicate features supporting class 1.
            coefficients = model.coef_[0]
            if int(prediction) == 0:
                coefficients = -coefficients

            contributions = features.toarray()[0] * coefficients
            feature_names = vectorizer.get_feature_names_out()
            top_indices = contributions.argsort()[::-1]

            st.write(f"Prediction: **{CLASS_NAMES[int(prediction)]}**")
            st.write("Words and phrases supporting this prediction:")

            shown = 0
            for index in top_indices:
                if contributions[index] <= 0:
                    break

                st.write(
                    f"- **{feature_names[index]}** "
                    f"(contribution: {contributions[index]:.3f})"
                )
                shown += 1

                if shown == 5:
                    break

            if shown == 0:
                st.info(
                    "No words or phrases in this headline contributed to the prediction."
                )


elif page == "About":
    st.title("About")
    st.write(
        "This app classifies news headlines as sarcastic or not sarcastic."
    )
    st.write("Model: Logistic Regression with TF-IDF text features.")
    st.write("Dataset: G2.Sarcasm_Headlines_Dataset.json")
    #Local man bravely defeats snooze button, arrives at work only three minutes late
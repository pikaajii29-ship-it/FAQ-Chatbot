import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖")

st.title("🤖 FAQ Chatbot")
st.write("Welcome! Ask me any question.")

faq_data = {
    "Question": [
        "What is AI?",
        "What is Python?",
        "What is Machine Learning?",
        "What is Data Science?",
        "What is Chatbot?",
        "What is Excel?",
        "What is HTML?",
        "What is Database?",
        "What is Computer?",
        "What is Programming?"
    ],
    "Answer": [
        "AI means Artificial Intelligence.",
        "Python is a programming language.",
        "Machine Learning is a part of AI.",
        "Data Science is used to analyze data.",
        "A chatbot answers user questions.",
        "Excel is used to manage data.",
        "HTML is used to create web pages.",
        "A database stores information.",
        "A computer is an electronic device.",
        "Programming means writing instructions for computers."
    ]
}

df = pd.DataFrame(faq_data)

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(df["Question"])

user_question = st.text_input("Enter your question:")

if st.button("Get Answer"):
    if user_question.strip():
        user_vector = vectorizer.transform([user_question])
        similarity = cosine_similarity(user_vector, vectors)
        best_match = similarity.argmax()

        if similarity[0][best_match] >= 0.20:
            st.success(df["Answer"].iloc[best_match])
        else:
            st.warning("Sorry, I don't know the answer.")
    else:
        st.warning("Please enter a question.")

st.subheader("Sample Questions")
for question in df["Question"]:
    st.write("•", question)
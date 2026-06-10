import streamlit as st
import joblib
import plotly.graph_objects as go
import random
import ollama


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

.result-real{
    background:#15261d;
    padding:20px;
    border-radius:15px;
    border-left:6px solid #4CAF50;
}

.result-fake{
    background:#2b1616;
    padding:20px;
    border-radius:15px;
    border-left:6px solid #ff4b4b;
}

.sample-button button{
    background-color:#4CAF50;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

model = joblib.load(
    "fake_news_model.pkl"
)

vectorizer = joblib.load(
    "vectorizer.pkl"
)

# =========================
# CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    color: #4CAF50;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 30px;
}

.result-real{
    background:#15261d;
    padding:20px;
    border-radius:15px;
    border-left:6px solid #4CAF50;
    margin-top:20px;
}

.result-fake{
    background:#2b1616;
    padding:20px;
    border-radius:15px;
    border-left:6px solid #ff4b4b;
    margin-top:20px;
}    

.news-card{
    background-color:#1E1E1E;
    padding:20px;
    border-radius:15px;
    margin-top:20px;
    border-left:6px solid #4CAF50;
}

.result-box {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    border-left: 6px solid #4CAF50;
    margin-top: 20px;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    width: 100%;
    height: 3em;
}

.stTextArea textarea {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

with st.sidebar:

    st.header("📌 Project Information")

    st.subheader("✨ Features")

    st.markdown("""
- ✅ Fake News Detection
- ✅ Explainable AI
- ✅ Confidence Analysis
- ✅ Authenticity Meter
- ✅ Probability Charts
- ✅ AI Explanation
- ✅ Random News Generator
""")

    st.subheader("🛠 Tech Stack")

    st.markdown("""
- Python
- Streamlit
- Scikit-Learn
- Plotly
- Ollama
- Qwen3
""")

    st.subheader("🎯 Applications")

    st.markdown("""
- Fact Checking
- Journalism
- Media Verification
- Explainable AI
- Misinformation Detection
""")

    st.subheader("🤖 Models")

    st.markdown("""
**Classifier**

Logistic Regression

**Vectorizer**

TF-IDF

**LLM**

Qwen3 (Ollama)
""")

    st.subheader("📈 Performance")

    st.success(
        "≈ 98% Accuracy"
    )
    st.subheader("🧠 Explainability")

    st.markdown("""
- Top Influential Words
- AI-Based Reasoning
- Probability Analysis
- Authenticity Meter
""")
# =========================
# HEADER
# =========================

st.markdown("""
<h1>📰 Fake News Detector</h1>

<p class="subtitle">
Detect whether a news article is REAL or FAKE using Machine Learning and NLP
</p>
""", unsafe_allow_html=True)

st.info("""
### Example

Paste any news article and the model will classify it as:

🟢 REAL NEWS

or

🔴 FAKE NEWS
""")

# =========================
# INPUT
# =========================

if st.button("Load Random News"):
    samples = [

    """
    WASHINGTON (Reuters) - The White House announced new climate initiatives on Tuesday.
    """,

    """
    NASA announced that astronauts aboard the International Space Station successfully completed a six-hour spacewalk to upgrade solar arrays.
    """,

    """
    Scientists discovered that drinking two liters of banana juice every day can make humans invisible for five minutes.
    """,

    """
    Apple unveiled its newest MacBook lineup featuring improved battery life and upgraded processors.
    """,

    """
    Researchers confirmed that dinosaurs are secretly living beneath Antarctica and communicating through Wi-Fi signals.
    """

    ]

    st.session_state.sample_news = random.choice(samples)

news = st.text_area(
    "Paste a news article",
    value=st.session_state.get(
        "sample_news",
        ""
    ),
    height=250
)

# =========================
# PREDICT
# =========================

if st.button("Predict"):

    if news.strip() == "":

        st.warning(
            "Please enter a news article."
        )

    else:

        # Vectorize
        news_vector = vectorizer.transform(
            [news]
        )

        # Prediction
        prediction = model.predict(
            news_vector
        )

        probability = model.predict_proba(
            news_vector
        )

        feature_names = vectorizer.get_feature_names_out()

        coefficients = model.coef_[0]

        word_scores = news_vector.multiply(coefficients)

        important_indices = word_scores.toarray()[0].argsort()

        top_fake = [
        feature_names[i]
        for i in important_indices[:8]
        ]

        top_real = [
            feature_names[i]
            for i in important_indices[-8:]
        ]

        fake_words = list(reversed(top_fake))

        real_words = list(reversed(top_real))

        confidence = probability.max() * 100

        real_prob = probability[0][1] * 100
        fake_prob = probability[0][0] * 100

        # ----------------------
        # Result Card
        # ----------------------

        if prediction[0] == 1:

            st.markdown(
                f"""
                <div class="result-real">
                <h2>🟢 REAL NEWS</h2>
                <h3>Confidence: {confidence:.2f}%</h3>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.subheader("Why the model thinks this is REAL")

            st.write(
                ", ".join(real_words)
            )    


            st.progress(
            confidence/100
            )    

        else:

            st.markdown(
                f"""
                <div class="result-fake">
                <h2>🔴 FAKE NEWS</h2>
                <h3>Confidence: {confidence:.2f}%</h3>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.subheader("Why the model thinks this is FAKE")

            st.write(
                ", ".join(fake_words)
            )    


            st.progress(
            confidence/100
            )

    fig = go.Figure()

    fig.add_trace(
    go.Bar(
        x=["Fake"],
        y=[fake_prob]
    )
)

    fig.add_trace(
    go.Bar(
        x=["Real"],
        y=[real_prob]
    )
)

    fig.update_layout(
        title="Prediction Probabilities",
        yaxis_title="Confidence (%)",
        template="plotly_dark"
        )

    st.plotly_chart(
        fig,
        use_container_width=True
    )    

        # ----------------------
        # Gauge Chart
        # ----------------------

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=real_prob,
            number={"suffix": "%"},
            title={"text": "Confidence"},
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "bar": {"color": "limegreen"},
                "steps":[
                    {"range":[0,40],"color":"darkred"},
                    {"range":[40,70],"color":"orange"},
                    {"range":[70,100],"color":"darkgreen"}
                ]
            }
            )
        )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )


    with st.spinner("AI analyzing article..."):

        explanation = ollama.chat(
            model="qwen3:1.7b",
            messages=[
                {
                    "role":"user",
                    "content":f"""
    The classifier predicted this news as:

    {"REAL" if prediction[0]==1 else "FAKE"}

        News article:

        {news}

        Explain why this article appears
        REAL or FAKE.

        Discuss:

        - Tone of writing
        - Presence of emotional language
        - Credibility of claims
        - Writing style
        - Any suspicious wording

        Keep the answer concise.

        Use bullet points.
        """
                    }
                ]
            )

        st.markdown("## 🤖 AI Explanation")

        st.markdown(
            explanation["message"]["content"]
        )
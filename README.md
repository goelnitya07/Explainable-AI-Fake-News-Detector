# 📰 Explainable AI Fake News Detector

An Explainable AI-powered Fake News Detection system built using **Machine Learning, NLP, Streamlit, and Ollama**.

The application classifies news articles as **REAL** or **FAKE**, provides confidence analysis, visualizations, influential keywords, and AI-generated explanations using a locally running Large Language Model.

---

## 🚀 Features

* ✅ Fake News Detection
* ✅ TF-IDF Vectorization
* ✅ Logistic Regression Classifier
* ✅ Confidence Score Analysis
* ✅ News Authenticity Meter
* ✅ Probability Visualization
* ✅ Explainable AI Predictions
* ✅ Top Influential Words
* ✅ AI Explanation with Ollama + Qwen3
* ✅ Random News Generator
* ✅ Interactive Streamlit Interface

---

## 🛠 Tech Stack

### Languages

* Python

### Libraries

* Streamlit
* Scikit-Learn
* Joblib
* Plotly
* Ollama

### NLP

* TF-IDF Vectorization

### Machine Learning

* Logistic Regression

### Local LLM

* Qwen3 (via Ollama)

---

## 📂 Project Structure

```text
Fake-News-Detector/
│
├── streamlit_app.py
├── fake_news_model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
└── data/
```

---

## 📈 Model Performance

* Test Accuracy: **~98%**
* Classification Type:

  * Real News
  * Fake News

---

## 📊 Visualizations

* Confidence Progress Bar
* Probability Bar Chart
* News Authenticity Meter
* Explainable AI Word Analysis

---

## 🤖 AI Explanation

The project integrates **Ollama + Qwen3** to generate natural-language explanations about why an article appears real or fake.

The explanation considers:

* Writing style
* Emotional language
* Credibility of claims
* Suspicious wording
* Overall tone

---

## Applications

* Fact Checking
* Journalism
* Media Verification
* Misinformation Detection
* Explainable AI (XAI)

---

## Installation

### Clone the repository

```bash
git clone https://github.com/goelnitya07/Fake-News-Detector.git
```

### Create virtual environment

```bash
python -m venv venv
```

### Activate virtual environment

Windows:

```bash
venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run streamlit_app.py
```

---

## Future Improvements

* News Source Credibility Checker
* Prediction History Dashboard
* Highlight Suspicious Words
* Word Cloud Visualization
* Multilingual Fake News Detection
* Transformer-Based Models

---

## Author

**Nitya Goel**

Built with ❤️ using Python, Streamlit, Scikit-Learn and Ollama.

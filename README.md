# 🧠 Smart Text Analyzer

A sleek, interactive Streamlit web application for Natural Language Processing (NLP) text analysis. Paste any text—whether an article, product review, social media post, or journal entry—to instantly uncover its emotional tone, objectivity level, key themes, and sentence-level sentiment patterns.

---

## ✨ Features

- 🎭 **Sentiment & Polarity Analysis**: Computes polarity from **-1.0** *(Very Negative)* to **+1.0** *(Very Positive)* with custom visual gauge cards and dynamic status badges.
- 📊 **Subjectivity Scoring**: Measures text objectivity from **0.0** *(Objective Fact)* to **1.0** *(Personal Opinion)*.
- ⏱️ **Text & Readability Metrics**: Calculates real-time word count, sentence count, and estimated reading time (based on 200 WPM).
- 📈 **Sentence-by-Sentence Breakdown**: Interactive bar chart and color-coded table tracking polarity and subjectivity across individual sentences.
- 🔑 **Keyword Extraction**: Filters out common stop words to display top keywords and word frequencies.
- 🎨 **Modern Dark Theme UI**: Styled with glassmorphism-inspired metric cards, vibrant green gradients, custom Inter typography, and polished CSS.

---

## 🛠️ Tech Stack

- **Framework**: [Streamlit](https://streamlit.io/)
- **NLP Engine**: [TextBlob](https://textblob.readthedocs.io/) & [NLTK](https://www.nltk.org/)
- **Data & Visualization**: [Pandas](https://pandas.pydata.org/)
- **Language**: Python 3.9+

---

## 📁 Project Structure

```
.
├── app.py              # Main Streamlit application script & custom UI layout
├── requirements.txt    # Python dependencies (streamlit, textblob, matplotlib, nltk)
├── README.md           # Project documentation
└── .gitignore          # Git ignore rules
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have **Python 3.9+** installed on your machine.

### 1. Clone or Download the Repository

```bash
git clone https://github.com/<your-username>/Smart-Text-Analyzer.git
cd "Smart Text Analyzer & Mood Board"
```

### 2. Set Up a Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The required NLTK corpora packages (`punkt`, `wordnet`, `brown`, etc.) will download automatically on first run.

---

## 💻 Running the Application

Launch the Streamlit app:

```bash
streamlit run app.py
```

Open your browser and navigate to `http://localhost:8501`.

---

## 📖 How to Use

1. **Paste Text**: Enter your text into the main input box.
2. **Analyze**: Click the **Analyze** button.
3. **Explore Results**:
   - **Metrics Bar**: View summary statistics (polarity, subjectivity, word count, sentence count, reading time).
   - **Visual Breakdown**: Dynamic visual gauge cards for sentiment and subjectivity.
   - **Sentence Breakdown**: Interactive bar chart and highlighted data table for line-by-line sentiment analysis.
   - **Top Keywords**: View frequency distribution of top keywords.

---

## 👤 Author

Made by **Daron John**.
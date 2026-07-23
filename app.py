import streamlit as st
from textblob import TextBlob
import pandas as pd
from collections import Counter
import re
import nltk

@st.cache_resource
def ensure_nltk_corpora():
    packages = ["punkt", "punkt_tab", "brown", "wordnet", "averaged_perceptron_tagger_eng", "conll2000", "movie_reviews"]
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

ensure_nltk_corpora()

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Text Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS for premium look
# ──────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }
    /* Restore icon font so Streamlit controls render glyphs, not text */
    [data-testid="stSidebarCollapsedControl"] *,
    [data-testid="collapsedControl"] *,
    button[kind="headerNoPadding"] span,
    [class*="material"],
    [data-testid="stIconMaterial"] {
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
        font-size: 24px !important;
        -webkit-font-feature-settings: 'liga' !important;
        font-feature-settings: 'liga' !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1a0f 0%, #132a1a 50%, #0d1f12 100%);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem !important;
    }
    section[data-testid="stSidebar"] * {
        color: #c8e6c9 !important;
    }
    section[data-testid="stSidebar"] h1 {
        color: #e8f5e9 !important;
        font-weight: 700;
        font-size: 1.4rem !important;
        margin-bottom: 0 !important;
    }
    section[data-testid="stSidebar"] hr {
        margin-top: 0.6rem !important;
        margin-bottom: 0.6rem !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #a5c4a7 !important;
        line-height: 1.55;
        font-size: 0.88rem !important;
        margin-bottom: 0.4rem !important;
    }
    section[data-testid="stSidebar"] .stMarkdown ul {
        margin-top: 0.2rem !important;
        margin-bottom: 0.4rem !important;
    }
    section[data-testid="stSidebar"] .stMarkdown li {
        font-size: 0.85rem !important;
        margin-bottom: 0.2rem !important;
    }

    /* ── Metric cards ── */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #0d1f12 0%, #152e1b 100%);
        border: 1px solid rgba(200,230,201,0.08);
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
        min-height: 120px;
    }
    div[data-testid="stMetric"] label {
        color: #81a784 !important;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 0.78rem !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e8f5e9 !important;
        font-weight: 700;
        font-size: 2rem !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        font-weight: 600;
        min-height: 1.5rem;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #2e7d32 0%, #66bb6a 100%);
        color: #ffffff !important;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 2.4rem;
        font-weight: 600;
        font-size: 1rem;
        letter-spacing: 0.02em;
        transition: transform 0.2s, box-shadow 0.2s;
        box-shadow: 0 4px 18px rgba(46,125,50,0.35);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 24px rgba(46,125,50,0.5);
    }
    .stButton > button:active {
        transform: translateY(0);
    }

    /* ── Text area ── */
    .stTextArea textarea {
        background: #0d1f12 !important;
        color: #c8e6c9 !important;
        border: 1px solid rgba(102,187,106,0.3) !important;
        border-radius: 14px !important;
        padding: 16px !important;
        font-size: 0.95rem !important;
        line-height: 1.7 !important;
        transition: border-color 0.3s;
    }
    .stTextArea textarea:focus {
        border-color: #66bb6a !important;
        box-shadow: 0 0 0 2px rgba(102,187,106,0.25) !important;
    }

    /* ── Divider ── */
    hr {
        border-color: rgba(255,255,255,0.06) !important;
    }

    /* ── Hide default header ── */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("# Smart Text Analyzer")
    st.markdown("---")
    st.markdown(
        """
        Paste any text — an article, tweet, review, or journal entry —
        and instantly uncover its **emotional tone** and **objectivity level**.

        **How it works**

        - **Polarity** measures sentiment from
          *−1.0 (very negative)* to *+1.0 (very positive)*.
        - **Subjectivity** ranges from
          *0.0 (objective fact)* to *1.0 (personal opinion)*.

        Powered by **TextBlob** NLP.
        """
    )
    st.markdown("---")
    st.caption("Built with Streamlit · Made by Daron John")

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _sentiment_label(polarity: float) -> tuple[str, str]:
    """Return (emoji, label) for a polarity score."""
    if polarity >= 0.6:
        return "😄", "Very Positive"
    if polarity >= 0.2:
        return "🙂", "Positive"
    if polarity > -0.2:
        return "😐", "Neutral"
    if polarity > -0.6:
        return "😟", "Negative"
    return "😢", "Very Negative"


def _subjectivity_label(subjectivity: float) -> tuple[str, str]:
    """Return (emoji, label) for a subjectivity score."""
    if subjectivity >= 0.7:
        return "💭", "Highly Subjective"
    if subjectivity >= 0.4:
        return "🤔", "Moderately Subjective"
    return "📊", "Mostly Objective"


def _polarity_color(polarity: float) -> str:
    if polarity >= 0.2:
        return "#66bb6a"
    if polarity > -0.2:
        return "#ffd54f"
    return "#ef5350"


def _subjectivity_color(subjectivity: float) -> str:
    if subjectivity >= 0.7:
        return "#ffb74d"
    if subjectivity >= 0.4:
        return "#ffd54f"
    return "#81c784"


# ──────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────
st.markdown("## Analyze Your Text")
st.markdown(
    "<p style='color:#9d9dbd; margin-top:-8px;'>Enter or paste your text below, then hit <strong>Analyze</strong>.</p>",
    unsafe_allow_html=True,
)

user_text = st.text_area(
    label="Your text",
    placeholder="Paste an article, review, tweet, journal entry …",
    height=200,
    label_visibility="collapsed",
)

analyze_clicked = st.button("Analyze", use_container_width=False)

# ──────────────────────────────────────────────
# Analysis
# ──────────────────────────────────────────────
if analyze_clicked:
    if not user_text.strip():
        st.warning("Please enter some text before analyzing.")
        st.stop()

    blob = TextBlob(user_text)
    polarity = round(blob.sentiment.polarity, 4)
    subjectivity = round(blob.sentiment.subjectivity, 4)

    sent_emoji, sent_label = _sentiment_label(polarity)
    subj_emoji, subj_label = _subjectivity_label(subjectivity)

    st.markdown("---")

    # ── Metric cards row ──
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            label="Polarity Score",
            value=f"{polarity:+.4f}",
            delta=sent_label,
            delta_color="normal" if polarity >= 0 else "inverse",
        )

    with col2:
        st.metric(
            label="Subjectivity Score",
            value=f"{subjectivity:.4f}",
            delta=subj_label,
            delta_color="off",
        )

    with col3:
        word_count = len(blob.words)
        st.metric(label="Word Count", value=f"{word_count:,}")

    with col4:
        sentence_count = len(blob.sentences)
        st.metric(label="Sentences", value=f"{sentence_count:,}")

    with col5:
        reading_wpm = 200
        total_seconds = int((word_count / reading_wpm) * 60)
        mins, secs = divmod(total_seconds, 60)
        if mins > 0:
            reading_display = f"{mins}m {secs}s"
        else:
            reading_display = f"{secs}s"
        st.metric(label="Est. Reading Time", value=reading_display, delta=f"{reading_wpm} WPM", delta_color="off")

    st.markdown("---")

    # ── Visual gauges ──
    st.markdown("### Visual Breakdown")

    gauge_col1, gauge_col2 = st.columns(2)

    with gauge_col1:
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #0d1f12, #152e1b);
                border-radius: 16px;
                padding: 28px;
                text-align: center;
                border: 1px solid rgba(200,230,201,0.08);
                box-shadow: 0 4px 24px rgba(0,0,0,0.3);
                min-height: 220px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
            ">
                <div>
                    <div style="font-size: 2.8rem; line-height: 1.2; margin-bottom: 8px;">{sent_emoji}</div>
                    <div style="color: {_polarity_color(polarity)}; font-size: 1.5rem; font-weight: 700; margin-bottom: 4px;">
                        {sent_label}
                    </div>
                    <div style="color: #81a784; font-size: 0.85rem;">
                        Polarity: {polarity:+.4f}
                    </div>
                </div>
                <div style="margin-top: 18px;">
                    <div style="
                        background: #081209;
                        border-radius: 8px;
                        height: 10px;
                        overflow: hidden;
                    ">
                        <div style="
                            width: {((polarity + 1) / 2) * 100:.1f}%;
                            height: 100%;
                            background: linear-gradient(90deg, #ef5350, #ffd54f, #66bb6a);
                            border-radius: 8px;
                        "></div>
                    </div>
                    <div style="display: flex; justify-content: space-between; color: #5a7d5c; font-size: 0.7rem; margin-top: 4px;">
                        <span>−1.0</span><span>0</span><span>+1.0</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with gauge_col2:
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #0d1f12, #152e1b);
                border-radius: 16px;
                padding: 28px;
                text-align: center;
                border: 1px solid rgba(200,230,201,0.08);
                box-shadow: 0 4px 24px rgba(0,0,0,0.3);
                min-height: 220px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
            ">
                <div>
                    <div style="font-size: 2.8rem; line-height: 1.2; margin-bottom: 8px;">{subj_emoji}</div>
                    <div style="color: {_subjectivity_color(subjectivity)}; font-size: 1.5rem; font-weight: 700; margin-bottom: 4px;">
                        {subj_label}
                    </div>
                    <div style="color: #81a784; font-size: 0.85rem;">
                        Subjectivity: {subjectivity:.4f}
                    </div>
                </div>
                <div style="margin-top: 18px;">
                    <div style="
                        background: #081209;
                        border-radius: 8px;
                        height: 10px;
                        overflow: hidden;
                    ">
                        <div style="
                            width: {subjectivity * 100:.1f}%;
                            height: 100%;
                            background: linear-gradient(90deg, #81c784, #ffd54f, #ffb74d);
                            border-radius: 8px;
                        "></div>
                    </div>
                    <div style="display: flex; justify-content: space-between; color: #5a7d5c; font-size: 0.7rem; margin-top: 4px;">
                        <span>0.0 (Objective)</span><span>1.0 (Subjective)</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Sentence-level breakdown chart ──
    if len(blob.sentences) > 1:
        st.markdown("### Sentence-by-Sentence Polarity")

        sentence_data = []
        for i, sentence in enumerate(blob.sentences, 1):
            s_polarity = round(sentence.sentiment.polarity, 4)
            s_subjectivity = round(sentence.sentiment.subjectivity, 4)
            preview = str(sentence).strip()
            if len(preview) > 80:
                preview = preview[:77] + "…"
            sentence_data.append(
                {
                    "Sentence": i,
                    "Preview": preview,
                    "Polarity": s_polarity,
                    "Subjectivity": s_subjectivity,
                }
            )

        df = pd.DataFrame(sentence_data)

        # Bar chart of polarity per sentence
        chart_df = df.set_index("Sentence")[["Polarity"]]
        st.bar_chart(chart_df, color="#66bb6a")

        # Detailed table
        st.markdown("#### Detailed Breakdown")
        st.dataframe(
            df.style.format({"Polarity": "{:+.4f}", "Subjectivity": "{:.4f}"})
            .background_gradient(subset=["Polarity"], cmap="RdYlGn", vmin=-1, vmax=1)
            .background_gradient(subset=["Subjectivity"], cmap="YlOrRd", vmin=0, vmax=1),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Add more sentences to see the sentence-by-sentence breakdown chart.")

    st.markdown("---")

    # ── Keyword frequency ──
    st.markdown("### Top Keywords")

    STOP_WORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had",
        "having", "do", "does", "did", "doing", "a", "an", "the", "and",
        "but", "if", "or", "because", "as", "until", "while", "of", "at",
        "by", "for", "with", "about", "against", "between", "through",
        "during", "before", "after", "above", "below", "to", "from",
        "up", "down", "in", "out", "on", "off", "over", "under", "again",
        "further", "then", "once", "here", "there", "when", "where",
        "why", "how", "all", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "s", "t", "can", "will",
        "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve",
        "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
        "haven", "isn", "ma", "mightn", "mustn", "needn", "shan",
        "shouldn", "wasn", "weren", "won", "wouldn", "also", "could",
        "would", "may", "might", "shall", "still", "us", "get", "got",
        "even", "much", "many", "like", "well", "back", "make", "made",
        "one", "two", "go", "going", "say", "said", "really", "thing",
        "things", "know", "think", "take", "see", "come", "want", "look",
        "use", "find", "give", "tell", "let", "put", "try", "keep",
        "ever", "every", "new", "old", "first", "last", "long", "great",
        "little", "right", "big", "small", "good", "bad",
    }

    # Tokenise, lowercase, strip non-alpha, filter stop words & short tokens
    tokens = re.findall(r"[a-zA-Z]+", user_text.lower())
    filtered = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]

    if filtered:
        top_n = 5
        counts = Counter(filtered).most_common(top_n)
        kw_df = pd.DataFrame(counts, columns=["Keyword", "Count"]).set_index("Keyword")

        st.bar_chart(kw_df, color="#ffd54f", horizontal=True)
    else:
        st.info("Not enough meaningful words to display keyword frequency.")

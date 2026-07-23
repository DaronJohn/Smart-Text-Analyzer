import re
from collections import Counter
from typing import Tuple

import nltk
import pandas as pd
import streamlit as st
from textblob import TextBlob

# ──────────────────────────────────────────────
# Constants & Configuration
# ──────────────────────────────────────────────
READING_WPM = 200

STOP_WORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "ain", "all", "also", "am",
        "an", "and", "any", "are", "aren", "as", "at", "back", "bad", "be", "because",
        "been", "before", "being", "below", "between", "big", "both", "but", "by", "can",
        "come", "could", "couldn", "d", "did", "didn", "do", "does", "doesn", "doing",
        "don", "down", "during", "each", "even", "ever", "every", "few", "find", "first",
        "for", "from", "further", "get", "give", "go", "going", "good", "got", "great",
        "had", "hadn", "has", "hasn", "have", "haven", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
        "isn", "it", "its", "itself", "just", "keep", "know", "last", "let", "like",
        "little", "ll", "long", "look", "m", "made", "make", "many", "may", "me",
        "might", "mightn", "more", "most", "much", "mustn", "my", "myself", "needn",
        "new", "no", "nor", "not", "now", "o", "of", "off", "old", "on", "once",
        "one", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
        "re", "really", "right", "s", "said", "same", "say", "see", "shan", "she",
        "should", "shouldn", "small", "so", "some", "such", "t", "take", "tell", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "thing", "things", "think", "this", "those", "through", "to", "too",
        "try", "two", "under", "until", "up", "us", "use", "ve", "very", "was",
        "wasn", "we", "well", "were", "weren", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "won", "would", "wouldn", "y", "you",
        "your", "yours", "yourself", "yourselves",
    }
)

NLTK_PACKAGES = [
    "punkt",
    "punkt_tab",
    "brown",
    "wordnet",
    "averaged_perceptron_tagger_eng",
    "conll2000",
    "movie_reviews",
]


@st.cache_resource
def ensure_nltk_corpora() -> None:
    """Download required NLTK corpora silently at startup."""
    for pkg in NLTK_PACKAGES:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


ensure_nltk_corpora()

# ──────────────────────────────────────────────
# Page Config & Styling
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Text Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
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
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────
def _get_sentiment_label(polarity: float) -> Tuple[str, str]:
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


def _get_subjectivity_label(subjectivity: float) -> Tuple[str, str]:
    """Return (emoji, label) for a subjectivity score."""
    if subjectivity >= 0.7:
        return "💭", "Highly Subjective"
    if subjectivity >= 0.4:
        return "🤔", "Moderately Subjective"
    return "📊", "Mostly Objective"


def _get_polarity_color(polarity: float) -> str:
    if polarity >= 0.2:
        return "#66bb6a"
    if polarity > -0.2:
        return "#ffd54f"
    return "#ef5350"


def _get_subjectivity_color(subjectivity: float) -> str:
    if subjectivity >= 0.7:
        return "#ffb74d"
    if subjectivity >= 0.4:
        return "#ffd54f"
    return "#81c784"


def _format_reading_time(word_count: int, wpm: int = READING_WPM) -> str:
    """Calculate estimated reading time in minutes and seconds."""
    total_seconds = int((word_count / wpm) * 60)
    mins, secs = divmod(total_seconds, 60)
    return f"{mins}m {secs}s" if mins > 0 else f"{secs}s"


def _render_gauge_card(
    emoji: str,
    label: str,
    color: str,
    score_label: str,
    score_value: str,
    val_percent: float,
    gradient: str,
    scale_left: str,
    scale_right: str,
) -> str:
    """Generate HTML card for polarity or subjectivity gauge."""
    return f"""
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
            <div style="font-size: 2.8rem; line-height: 1.2; margin-bottom: 8px;">{emoji}</div>
            <div style="color: {color}; font-size: 1.5rem; font-weight: 700; margin-bottom: 4px;">
                {label}
            </div>
            <div style="color: #81a784; font-size: 0.85rem;">
                {score_label}: {score_value}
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
                    width: {val_percent:.1f}%;
                    height: 100%;
                    background: {gradient};
                    border-radius: 8px;
                "></div>
            </div>
            <div style="display: flex; justify-content: space-between; color: #5a7d5c; font-size: 0.7rem; margin-top: 4px;">
                <span>{scale_left}</span><span>{scale_right}</span>
            </div>
        </div>
    </div>
    """


# ──────────────────────────────────────────────
# Component Renderers
# ──────────────────────────────────────────────
def render_sidebar() -> None:
    """Render sidebar navigation and app information."""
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


def render_metrics(
    polarity: float,
    subjectivity: float,
    sent_label: str,
    subj_label: str,
    word_count: int,
    sentence_count: int,
) -> None:
    """Render top 5 metric cards in a single row."""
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
        st.metric(label="Word Count", value=f"{word_count:,}")

    with col4:
        st.metric(label="Sentences", value=f"{sentence_count:,}")

    with col5:
        reading_display = _format_reading_time(word_count)
        st.metric(
            label="Est. Reading Time",
            value=reading_display,
            delta=f"{READING_WPM} WPM",
            delta_color="off",
        )


def render_visual_gauges(
    polarity: float,
    subjectivity: float,
    sent_emoji: str,
    sent_label: str,
    subj_emoji: str,
    subj_label: str,
) -> None:
    """Render side-by-side visual breakdown cards."""
    st.markdown("### Visual Breakdown")
    gauge_col1, gauge_col2 = st.columns(2)

    polarity_percent = ((polarity + 1) / 2) * 100
    subjectivity_percent = subjectivity * 100

    with gauge_col1:
        card_html = _render_gauge_card(
            emoji=sent_emoji,
            label=sent_label,
            color=_get_polarity_color(polarity),
            score_label="Polarity",
            score_value=f"{polarity:+.4f}",
            val_percent=polarity_percent,
            gradient="linear-gradient(90deg, #ef5350, #ffd54f, #66bb6a)",
            scale_left="−1.0 (Negative)",
            scale_right="+1.0 (Positive)",
        )
        st.markdown(card_html, unsafe_allow_html=True)

    with gauge_col2:
        card_html = _render_gauge_card(
            emoji=subj_emoji,
            label=subj_label,
            color=_get_subjectivity_color(subjectivity),
            score_label="Subjectivity",
            score_value=f"{subjectivity:.4f}",
            val_percent=subjectivity_percent,
            gradient="linear-gradient(90deg, #81c784, #ffd54f, #ffb74d)",
            scale_left="0.0 (Objective)",
            scale_right="1.0 (Subjective)",
        )
        st.markdown(card_html, unsafe_allow_html=True)


def render_sentence_breakdown(blob: TextBlob) -> None:
    """Render sentence-level sentiment chart and detailed table."""
    if len(blob.sentences) <= 1:
        st.info("Add more sentences to see the sentence-by-sentence breakdown chart.")
        return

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

    # Polarity Bar Chart
    chart_df = df.set_index("Sentence")[["Polarity"]]
    st.bar_chart(chart_df, color="#66bb6a")

    # Detailed Table
    st.markdown("#### Detailed Breakdown")
    st.dataframe(
        df.style.format({"Polarity": "{:+.4f}", "Subjectivity": "{:.4f}"})
        .background_gradient(subset=["Polarity"], cmap="RdYlGn", vmin=-1, vmax=1)
        .background_gradient(subset=["Subjectivity"], cmap="YlOrRd", vmin=0, vmax=1),
        use_container_width=True,
        hide_index=True,
    )


def render_keyword_frequency(text: str) -> None:
    """Render top keywords frequency chart."""
    st.markdown("### Top Keywords")

    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    filtered = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]

    if filtered:
        counts = Counter(filtered).most_common(5)
        kw_df = pd.DataFrame(counts, columns=["Keyword", "Count"]).set_index("Keyword")
        st.bar_chart(kw_df, color="#ffd54f", horizontal=True)
    else:
        st.info("Not enough meaningful words to display keyword frequency.")


# ──────────────────────────────────────────────
# Main Application Flow
# ──────────────────────────────────────────────
def main() -> None:
    render_sidebar()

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

    if st.button("Analyze", use_container_width=False):
        if not user_text.strip():
            st.warning("Please enter some text before analyzing.")
            return

        blob = TextBlob(user_text)
        polarity = round(blob.sentiment.polarity, 4)
        subjectivity = round(blob.sentiment.subjectivity, 4)

        sent_emoji, sent_label = _get_sentiment_label(polarity)
        subj_emoji, subj_label = _get_subjectivity_label(subjectivity)

        word_count = len(blob.words)
        sentence_count = len(blob.sentences)

        st.markdown("---")
        render_metrics(
            polarity=polarity,
            subjectivity=subjectivity,
            sent_label=sent_label,
            subj_label=subj_label,
            word_count=word_count,
            sentence_count=sentence_count,
        )

        st.markdown("---")
        render_visual_gauges(
            polarity=polarity,
            subjectivity=subjectivity,
            sent_emoji=sent_emoji,
            sent_label=sent_label,
            subj_emoji=subj_emoji,
            subj_label=subj_label,
        )

        st.markdown("---")
        render_sentence_breakdown(blob)

        st.markdown("---")
        render_keyword_frequency(user_text)


if __name__ == "__main__":
    main()

"""
╔══════════════════════════════════════════════════════════════════════╗
║         SMART QUESTION PAPER GENERATOR                              ║
║         Tech Stack: Python | NLP (spaCy/NLTK) | Ollama Llama3 | Streamlit ║
╚══════════════════════════════════════════════════════════════════════╝

SETUP INSTRUCTIONS:
  1. Install Ollama:     https://ollama.com
  2. Pull model:         ollama pull llama3
  3. Start server:       ollama serve
  4. Install packages:   pip install streamlit requests nltk spacy
  5. Download spaCy:     python -m spacy download en_core_web_sm
  6. Run app:            streamlit run app.py
"""

import streamlit as st
import requests
import json
import re
import time
import io
import nltk
import spacy
from collections import Counter

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"

DIFFICULTY_PROMPTS = {
    "Easy":   "basic recall, definitions, and simple understanding",
    "Medium": "application, analysis, and moderate reasoning",
    "Hard":   "synthesis, evaluation, and advanced critical thinking",
}

QUESTION_TYPES = {
    "Multiple Choice (MCQ)": "multiple choice questions with 4 options (A, B, C, D) and indicate the correct answer",
    "Short Answer":          "short answer questions (2–3 sentence answers expected)",
    "Long Answer / Essay":   "essay-style long answer questions requiring detailed explanations",
    "True / False":          "true/false questions and state whether each is True or False",
    "Fill in the Blank":     "fill-in-the-blank questions with the answer provided at the end",
    "Mixed (All Types)":     "a balanced mix of MCQ, short answer, true/false, and fill-in-the-blank questions",
}

# ─────────────────────────────────────────────────────────────
# NLP SETUP  (download silently on first run)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_nlp():
    nltk.download("punkt",      quiet=True)
    nltk.download("stopwords",  quiet=True)
    nltk.download("punkt_tab",  quiet=True)
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        st.warning("spaCy model not found. Run: python -m spacy download en_core_web_sm")
        nlp = None
    return nlp

# ─────────────────────────────────────────────────────────────
# NLP ANALYSIS
# ─────────────────────────────────────────────────────────────
def analyze_text(text: str, nlp):
    """Extract key topics, entities, and statistics from the input text."""
    result = {
        "word_count":   len(text.split()),
        "sentences":    0,
        "key_topics":   [],
        "entities":     [],
        "top_keywords": [],
    }

    # Sentence count via NLTK
    try:
        sentences = nltk.sent_tokenize(text)
        result["sentences"] = len(sentences)
    except Exception:
        result["sentences"] = text.count(".") + text.count("!") + text.count("?")

    if nlp is None:
        return result

    doc = nlp(text[:10000])  # cap to avoid memory issues on huge pastes

    # Named entities
    entity_labels = ["PERSON", "ORG", "GPE", "EVENT", "WORK_OF_ART", "LAW", "PRODUCT"]
    entities = [ent.text for ent in doc.ents if ent.label_ in entity_labels]
    result["entities"] = list(dict.fromkeys(entities))[:10]

    # Key noun phrases as topics
    noun_phrases = [chunk.text.strip() for chunk in doc.noun_chunks
                    if len(chunk.text.strip()) > 3]
    freq = Counter(noun_phrases)
    result["key_topics"] = [phrase for phrase, _ in freq.most_common(8)]

    # Top keywords (non-stop nouns/verbs)
    stopwords = set(nltk.corpus.stopwords.words("english"))
    keywords = [
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ("NOUN", "VERB", "ADJ")
        and token.is_alpha
        and token.lemma_.lower() not in stopwords
        and len(token.lemma_) > 3
    ]
    result["top_keywords"] = [w for w, _ in Counter(keywords).most_common(10)]

    return result


# ─────────────────────────────────────────────────────────────
# OLLAMA CONNECTION CHECK
# ─────────────────────────────────────────────────────────────
def check_ollama() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def list_ollama_models() -> list[str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        data = r.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────────────────────
def build_prompt(
    topic: str,
    content: str,
    num_questions: int,
    difficulty: str,
    q_type: str,
    subject: str,
    marks_per_q: int,
    include_answers: bool,
) -> str:
    q_instruction = QUESTION_TYPES[q_type]
    diff_instruction = DIFFICULTY_PROMPTS[difficulty]
    total_marks = num_questions * marks_per_q

    answer_note = (
        "Include the correct answer or model answer immediately after each question, clearly labeled 'Answer:'."
        if include_answers
        else "Do NOT include answers. Only provide the questions."
    )

    return f"""You are an expert educator and question paper designer for {subject}.

TASK: Generate a professional question paper based on the provided content.

CONTENT/TOPIC:
{content[:4000]}

REQUIREMENTS:
- Topic/Title: {topic}
- Subject: {subject}
- Total Questions: {num_questions}
- Question Type: Generate {q_instruction}
- Difficulty Level: {diff_instruction}
- Marks per Question: {marks_per_q} marks
- Total Marks: {total_marks}

FORMATTING RULES:
1. Start with a paper header: Subject, Topic, Total Marks, Time Allowed, Date.
2. Number every question clearly (Q1, Q2, …).
3. Show marks in brackets at the end of each question e.g. [{marks_per_q} marks].
4. For MCQ: list options as (A) (B) (C) (D).
5. For Fill-in-the-Blank: use ______ for the blank.
6. {answer_note}
7. Keep language clear, unambiguous, and academically appropriate.
8. Questions must be directly based on the provided content — do not invent unrelated facts.

Generate the complete question paper now:"""


# ─────────────────────────────────────────────────────────────
# OLLAMA CALL
# ─────────────────────────────────────────────────────────────
def generate_questions(prompt: str, model: str, temperature: float = 0.7) -> str:
    payload = {
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {"temperature": temperature, "num_predict": 2048},
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=180)
        if response.status_code == 200:
            return response.json().get("response", "No response received.")
        return f"❌ Ollama error {response.status_code}: {response.text}"
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to Ollama. Make sure it is running: `ollama serve`"
    except requests.exceptions.Timeout:
        return "❌ Request timed out. The model may be loading — try again in a moment."
    except Exception as e:
        return f"❌ Unexpected error: {e}"


# ─────────────────────────────────────────────────────────────
# EXPORT HELPERS
# ─────────────────────────────────────────────────────────────
def to_plain_text(paper: str, meta: dict) -> str:
    header = (
        f"{'='*60}\n"
        f"  QUESTION PAPER\n"
        f"  Subject   : {meta['subject']}\n"
        f"  Topic     : {meta['topic']}\n"
        f"  Difficulty: {meta['difficulty']}\n"
        f"  Questions : {meta['num_q']}  |  Marks: {meta['total_marks']}\n"
        f"{'='*60}\n\n"
    )
    return header + paper


def to_html(paper: str, meta: dict) -> str:
    escaped = paper.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    lines = escaped.split("\n")
    html_lines = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^Q\d+[.):]", stripped):
            html_lines.append(f'<p class="question"><strong>{stripped}</strong></p>')
        elif stripped.lower().startswith("answer:"):
            html_lines.append(f'<p class="answer">✅ {stripped}</p>')
        elif stripped.startswith("(A)") or stripped.startswith("(B)") \
             or stripped.startswith("(C)") or stripped.startswith("(D)"):
            html_lines.append(f'<p class="option">&nbsp;&nbsp;&nbsp;{stripped}</p>')
        elif stripped:
            html_lines.append(f"<p>{stripped}</p>")
        else:
            html_lines.append("<br>")
    body = "\n".join(html_lines)

    # NOTE: Using a regular string (not f-string) for the CSS block to avoid
    # brace-escaping issues, then formatting only the dynamic parts separately.
    css = """
  body      { font-family: Georgia, serif; max-width: 860px; margin: 40px auto; padding: 20px; color: #000000; }
  h1        { text-align: center; border-bottom: 2px solid #2c3e50; padding-bottom: 10px; color: #000000; }
  .meta     { background: #f0f4f8; padding: 12px 20px; border-radius: 6px; margin-bottom: 24px; font-size: 0.9em; color: #000000; }
  .question { margin-top: 18px; color: #000000; }
  .option   { color: #000000; margin: 2px 0; }
  .answer   { background: #e8f5e9; padding: 6px 12px; border-left: 4px solid #27ae60; color: #000000; border-radius: 4px; }
"""

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"UTF-8\">\n"
        f"<title>{meta['topic']} — Question Paper</title>\n"
        "<style>\n"
        + css +
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>📄 {meta['topic']}</h1>\n"
        "<div class=\"meta\">\n"
        f"  <strong>Subject:</strong> {meta['subject']} &nbsp;|&nbsp;\n"
        f"  <strong>Difficulty:</strong> {meta['difficulty']} &nbsp;|&nbsp;\n"
        f"  <strong>Total Marks:</strong> {meta['total_marks']} &nbsp;|&nbsp;\n"
        f"  <strong>Questions:</strong> {meta['num_q']}\n"
        "</div>\n"
        + body +
        "\n</body>\n</html>"
    )


# ─────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Smart Question Paper Generator",
        page_icon="📝",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Custom CSS ──────────────────────────────────────────
    st.markdown("""
    <style>
      .main-title  { font-size:2.4rem; font-weight:800; color:#1a3a5c; margin-bottom:0; }
      .subtitle    { color:#5d7a9a; font-size:1rem; margin-bottom:1.5rem; }
      .stat-box    { background:#f0f4f8; border-radius:10px; padding:14px 18px;
                     border-left:4px solid #3b82f6; margin:6px 0; }
      .stat-label  { font-size:0.75rem; color:#6b7280; text-transform:uppercase; letter-spacing:.05em; }
      .stat-value  { font-size:1.4rem; font-weight:700; color:#1e40af; }
      .tag         { display:inline-block; background:#dbeafe; color:#1e40af; border-radius:20px;
                     padding:2px 10px; font-size:0.78rem; margin:2px; }
      .paper-box   { background:#fafafa; border:1px solid #e2e8f0; border-radius:12px;
                     padding:24px; font-family:Georgia,serif; line-height:1.8; white-space:pre-wrap;
                     color:#000000 !important; }
      .success-banner { background:#d1fae5; border:1px solid #6ee7b7; border-radius:8px;
                        padding:10px 16px; color:#065f46; font-weight:600; }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ──────────────────────────────────────────────
    st.markdown('<p class="main-title">📝 Smart Question Paper Generator</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Powered by Python · NLP (spaCy/NLTK) · Ollama Llama 3 · Streamlit</p>',
                unsafe_allow_html=True)

    # ── Ollama status ────────────────────────────────────────
    ollama_ok = check_ollama()
    if ollama_ok:
        models = list_ollama_models()
        st.success(f"✅ Ollama connected — {len(models)} model(s) available")
    else:
        st.error("❌ Ollama not detected. Start it with: `ollama serve`  then reload.")

    nlp = load_nlp()

    # ── Sidebar — Configuration ──────────────────────────────
    with st.sidebar:
        st.header("⚙️ Paper Configuration")

        subject = st.text_input("Subject / Course", value="Computer Science",
                                placeholder="e.g. Biology, History, Math…")
        topic = st.text_input("Paper Topic / Title", value="",
                              placeholder="e.g. Photosynthesis, World War II…")

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            num_questions = st.number_input("No. of Questions", min_value=1, max_value=30, value=5)
        with col2:
            marks_per_q = st.number_input("Marks / Question", min_value=1, max_value=20, value=2)

        difficulty = st.select_slider("Difficulty", options=["Easy", "Medium", "Hard"], value="Medium")

        q_type = st.selectbox("Question Type", list(QUESTION_TYPES.keys()), index=0)

        include_answers = st.toggle("Include Answer Key", value=True)

        st.divider()

        st.subheader("🤖 Model Settings")
        available_models = list_ollama_models() if ollama_ok else [OLLAMA_MODEL]
        selected_model = st.selectbox("Ollama Model", available_models,
                                      index=0 if available_models else 0)
        temperature = st.slider("Creativity (Temperature)", 0.1, 1.0, 0.7, 0.05)

        st.divider()
        st.caption("Total marks: **{}**".format(num_questions * marks_per_q))

    # ── Main Area — Two tabs ─────────────────────────────────
    tab_input, tab_output, tab_help = st.tabs(["📥 Input Content", "📄 Generated Paper", "❓ How to Use"])

    # ── TAB 1: Input ─────────────────────────────────────────
    with tab_input:
        st.subheader("Paste your study material or textbook content")
        content_input = st.text_area(
            label="Content",
            placeholder=(
                "Paste your notes, chapter text, or topic description here…\n\n"
                "Example:\nPhotosynthesis is the process by which green plants convert sunlight "
                "into chemical energy using carbon dioxide and water, producing glucose and oxygen…"
            ),
            height=340,
            label_visibility="collapsed",
        )

        # NLP Analysis panel
        if content_input.strip():
            with st.expander("🔍 NLP Content Analysis", expanded=True):
                analysis = analyze_text(content_input, nlp)
                c1, c2, c3 = st.columns(3)
                c1.metric("Words", analysis["word_count"])
                c2.metric("Sentences", analysis["sentences"])
                c3.metric("Topics Found", len(analysis["key_topics"]))

                if analysis["key_topics"]:
                    st.markdown("**Key Topics:**")
                    st.markdown(" ".join(f'<span class="tag">{t}</span>'
                                        for t in analysis["key_topics"]), unsafe_allow_html=True)

                if analysis["entities"]:
                    st.markdown("**Named Entities:**")
                    st.markdown(" ".join(f'<span class="tag">{e}</span>'
                                        for e in analysis["entities"]), unsafe_allow_html=True)

                if analysis["top_keywords"]:
                    st.markdown("**Top Keywords:**")
                    st.markdown(" ".join(f'<span class="tag">{k}</span>'
                                        for k in analysis["top_keywords"]), unsafe_allow_html=True)

        # Generate button
        st.markdown("")
        generate_btn = st.button(
            "🚀 Generate Question Paper",
            type="primary",
            disabled=not ollama_ok,
            use_container_width=True,
        )

        if generate_btn:
            if not content_input.strip():
                st.warning("⚠️ Please paste some content first.")
            elif not topic.strip():
                st.warning("⚠️ Please enter a topic/title in the sidebar.")
            else:
                meta = {
                    "subject":     subject,
                    "topic":       topic,
                    "difficulty":  difficulty,
                    "num_q":       num_questions,
                    "total_marks": num_questions * marks_per_q,
                }

                prompt = build_prompt(
                    topic           = topic,
                    content         = content_input,
                    num_questions   = num_questions,
                    difficulty      = difficulty,
                    q_type          = q_type,
                    subject         = subject,
                    marks_per_q     = marks_per_q,
                    include_answers = include_answers,
                )

                with st.spinner(f"🤖 Llama 3 is generating your {q_type} paper…"):
                    start = time.time()
                    result = generate_questions(prompt, selected_model, temperature)
                    elapsed = time.time() - start

                if result.startswith("❌"):
                    st.error(result)
                else:
                    st.session_state["paper"]   = result
                    st.session_state["meta"]    = meta
                    st.session_state["elapsed"] = round(elapsed, 1)
                    st.markdown(
                        f'<div class="success-banner">✅ Paper generated in {elapsed:.1f}s — '
                        f'switch to the <b>Generated Paper</b> tab to view and download.</div>',
                        unsafe_allow_html=True,
                    )

    # ── TAB 2: Output ────────────────────────────────────────
    with tab_output:
        if "paper" not in st.session_state:
            st.info("No paper generated yet. Fill in the details and click **Generate Question Paper**.")
        else:
            paper   = st.session_state["paper"]
            meta    = st.session_state["meta"]
            elapsed = st.session_state.get("elapsed", "—")

            # Stats
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Subject",      meta["subject"])
            col2.metric("Difficulty",   meta["difficulty"])
            col3.metric("Total Marks",  meta["total_marks"])
            col4.metric("Generated in", f"{elapsed}s")

            st.divider()

            # Paper display
            st.markdown(f'<div class="paper-box">{paper}</div>', unsafe_allow_html=True)

            st.divider()
            st.subheader("⬇️ Export / Download")

            dl1, dl2, dl3 = st.columns(3)

            with dl1:
                txt_content = to_plain_text(paper, meta)
                st.download_button(
                    label="📄 Download .txt",
                    data=txt_content,
                    file_name=f"{meta['topic'].replace(' ','_')}_questions.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            with dl2:
                html_content = to_html(paper, meta)
                st.download_button(
                    label="🌐 Download .html",
                    data=html_content,
                    file_name=f"{meta['topic'].replace(' ','_')}_questions.html",
                    mime="text/html",
                    use_container_width=True,
                )

            with dl3:
                json_content = json.dumps(
                    {"meta": meta, "generated_paper": paper}, indent=2, ensure_ascii=False
                )
                st.download_button(
                    label="🗃️ Download .json",
                    data=json_content,
                    file_name=f"{meta['topic'].replace(' ','_')}_questions.json",
                    mime="application/json",
                    use_container_width=True,
                )

            # Regenerate
            st.divider()
            if st.button("🔄 Regenerate (different output)", use_container_width=True):
                st.info("Switch back to the **Input Content** tab and click Generate again.")

    # ── TAB 3: Help ──────────────────────────────────────────
    with tab_help:
        st.markdown("""
## 🚀 Quick Start

### 1 — Install Ollama
```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows → download installer from https://ollama.com
```

### 2 — Pull Llama 3 & start the server
```bash
ollama pull llama3
ollama serve          # leave this terminal open
```

### 3 — Install Python dependencies
```bash
pip install streamlit requests nltk spacy
python -m spacy download en_core_web_sm
```

### 4 — Run the app
```bash
streamlit run app.py
```

---

## 🧠 How It Works

| Layer | Tech | Role |
|---|---|---|
| **UI** | Streamlit | Interactive web interface |
| **NLP** | spaCy + NLTK | Extracts topics, entities, keywords from your text |
| **LLM** | Ollama + Llama 3 | Generates contextual questions via local inference |
| **Export** | Python | Saves paper as TXT / HTML / JSON |

---

## 📋 Workflow

1. **Configure** — Set subject, topic, difficulty, question type in the sidebar
2. **Paste Content** — Add your notes or textbook chapter
3. **Analyse** — NLP panel shows key topics and entities extracted
4. **Generate** — Llama 3 creates a tailored question paper
5. **Download** — Export as TXT, HTML, or JSON

---

## 💡 Tips

- Paste **200–1000 words** of focused content for best results
- Use **Mixed** question type for a complete exam paper
- **Temperature 0.3–0.5** → consistent, factual questions
- **Temperature 0.7–0.9** → more creative, varied phrasing
- Toggle **Include Answer Key** for teacher copies
""")

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
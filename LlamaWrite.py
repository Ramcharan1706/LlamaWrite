from __future__ import annotations

import io
import os
import re
from datetime import datetime

import streamlit as st
from huggingface_hub import InferenceClient
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from xml.sax.saxutils import escape

APP_TITLE = "LlamaWrite AI"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 2rem; padding-bottom: 3rem;}
.hero {padding: 1.6rem 1.8rem; border-radius: 18px;
       background: linear-gradient(120deg,#172554,#4c1d95);
       color: white; margin-bottom: 1.3rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#e0e7ff; margin:.45rem 0 0 0;}
div[data-testid="stMetric"] {background: rgba(120,120,140,.08);
    border: 1px solid rgba(120,120,140,.18); padding: 12px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


def get_secret(name: str, default: str = "") -> str:
    """Read a Streamlit secret, falling back to an environment variable."""
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = os.getenv(name, default)
    return str(value or os.getenv(name, default)).strip()


def get_client() -> InferenceClient:
    token = get_secret("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "AI is not configured. Add HF_TOKEN in Streamlit Cloud → "
            "App settings → Secrets. Never put the token in this Python file."
        )
    return InferenceClient(token=token, timeout=90)


def ask_ai(prompt: str, system_prompt: str, max_tokens: int, temperature: float) -> str:
    model = get_secret("HF_MODEL", DEFAULT_MODEL)
    client = get_client()
    result = client.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    text = result.choices[0].message.content
    if not text or not text.strip():
        raise RuntimeError("The model returned an empty response. Please try again.")
    return text.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def extract_keywords(text: str, limit: int = 10) -> list[tuple[str, int]]:
    words = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", text.lower())
    stop = {
        "the", "and", "for", "that", "with", "this", "from", "your", "you",
        "are", "was", "were", "will", "would", "could", "should", "have",
        "has", "had", "not", "but", "about", "into", "their", "there",
        "they", "them", "then", "than", "also", "its", "our", "out",
        "can", "all", "how", "what", "when", "where", "why", "who",
        "which", "while", "because", "been", "being", "more", "most",
        "some", "such", "each", "other", "over", "under", "very",
    }
    counts: dict[str, int] = {}
    for word in words:
        if word not in stop:
            counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda item: item[1], reverse=True)[:limit]


def make_docx(title: str, body: str) -> bytes:
    doc = Document()
    doc.add_heading(title or "LlamaWrite document", 0)
    for line in body.splitlines():
        clean = line.strip()
        if not clean:
            doc.add_paragraph("")
        elif clean.startswith("### "):
            doc.add_heading(clean[4:], level=3)
        elif clean.startswith("## "):
            doc.add_heading(clean[3:], level=2)
        elif clean.startswith("# "):
            doc.add_heading(clean[2:], level=1)
        elif clean.startswith("- ") or clean.startswith("* "):
            doc.add_paragraph(clean[2:], style="List Bullet")
        else:
            doc.add_paragraph(clean)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def make_pdf(title: str, body: str) -> bytes:
    buffer = io.BytesIO()
    pdf = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=48, leftMargin=48,
        topMargin=48, bottomMargin=48
    )
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title or "LlamaWrite document"), styles["Title"]),
             Spacer(1, 16)]
    for line in body.splitlines():
        clean = line.strip()
        if not clean:
            story.append(Spacer(1, 8))
        else:
            clean = re.sub(r"^#{1,3}\s*", "", clean)
            clean = re.sub(r"^[-*]\s+", "• ", clean)
            story.append(Paragraph(escape(clean), styles["BodyText"]))
            story.append(Spacer(1, 5))
    pdf.build(story)
    return buffer.getvalue()


def save_history(title: str, body: str, kind: str) -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.insert(0, {
        "title": title or kind,
        "body": body,
        "kind": kind,
        "created": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    })
    st.session_state.history = st.session_state.history[:20]


def show_output(title: str, body: str, kind: str) -> None:
    st.session_state.current_title = title
    st.session_state.current_output = body
    st.session_state.current_kind = kind
    save_history(title, body, kind)


def download_controls(title: str, body: str, key: str) -> None:
    col1, col2, col3 = st.columns(3)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.lower()).strip("-") or "llamawrite"
    with col1:
        st.download_button("⬇️ Download TXT", body, f"{safe_name}.txt",
                           "text/plain", key=f"{key}_txt", use_container_width=True)
    with col2:
        st.download_button("⬇️ Download DOCX", make_docx(title, body),
                           f"{safe_name}.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           key=f"{key}_docx", use_container_width=True)
    with col3:
        st.download_button("⬇️ Download PDF", make_pdf(title, body),
                           f"{safe_name}.pdf", "application/pdf",
                           key=f"{key}_pdf", use_container_width=True)


st.markdown("""
<div class="hero">
  <h1>✍️ LlamaWrite AI</h1>
  <p>Your workspace for drafting, improving and repurposing content.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("LlamaWrite")
    st.caption("AI writing workspace")
    model_name = get_secret("HF_MODEL", DEFAULT_MODEL)
    st.caption(f"Model: `{model_name}`")
    st.divider()
    st.markdown("**Writing toolkit**")
    st.markdown("- Blog and article drafts\n- Essays and study notes\n- Social media content\n- Rewriting and editing\n- SEO checks and exports")
    st.divider()
    st.caption("Your AI provider token is read from Streamlit Secrets, never from the source code.")

create_tab, improve_tab, repurpose_tab, seo_tab, history_tab = st.tabs(
    ["✍️ Create", "✨ Improve", "🔁 Repurpose", "🔎 SEO Check", "📚 History"]
)

with create_tab:
    left, right = st.columns([2, 1])
    with left:
        topic = st.text_area("What would you like to write about?",
                             placeholder="Example: How students can use AI responsibly",
                             height=120, key="create_topic")
        details = st.text_area("Key points or context (optional)", height=90,
                               placeholder="Add facts, notes, links or points to include.")
    with right:
        content_type = st.selectbox("Content type", [
            "Blog post", "Essay", "How-to guide", "LinkedIn post",
            "Instagram caption", "Newsletter", "Product description",
            "YouTube script", "Study notes"
        ])
        tone = st.selectbox("Tone", [
            "Clear and informative", "Professional", "Friendly and conversational",
            "Persuasive", "Academic", "Creative and engaging"
        ])
        audience = st.selectbox("Target audience", [
            "General readers", "Students", "Beginners", "Professionals",
            "Technical readers", "Potential customers"
        ])
        length = st.select_slider("Approximate length", options=[
            "Short (300 words)", "Medium (600 words)", "Long (1,000 words)"
        ], value="Medium (600 words)")
        temperature = st.slider("Creativity", 0.1, 1.0, 0.65, 0.05)

    if st.button("✨ Generate content", type="primary", use_container_width=True):
        if len(topic.strip()) < 8:
            st.warning("Please enter a more specific topic (at least 8 characters).")
        else:
            target_words = length.split("(")[1].split()[0]
            prompt = f"""Create a {content_type.lower()} about: {topic.strip()}

Additional context and key points:
{details.strip() or "No extra context supplied."}

Requirements:
- Target audience: {audience}
- Tone: {tone}
- Approximate length: {target_words} words
- Use a compelling, relevant title.
- Organize long content with useful headings.
- Avoid repetitive introductions and filler.
- Do not invent statistics, quotations, studies, URLs or citations.
- If facts are uncertain or need verification, clearly flag them.
- Return only the finished content."""
            with st.spinner("Writing your draft..."):
                try:
                    output = ask_ai(
                        prompt,
                        "You are LlamaWrite, a careful and helpful writing assistant. "
                        "Write original, coherent content. Follow the requested format. "
                        "Never fabricate sources or factual claims.",
                        1400 if "Long" in length else 900,
                        temperature,
                    )
                    show_output(topic.strip(), output, content_type)
                    st.success("Draft generated.")
                except Exception as exc:
                    st.error(f"Generation failed: {exc}")
    if st.session_state.get("current_output") and st.session_state.get("current_kind") != "Improved text":
        st.subheader("Your draft")
        st.markdown(st.session_state.current_output)
        download_controls(st.session_state.current_title,
                          st.session_state.current_output, "create_download")

with improve_tab:
    source_text = st.text_area("Paste the text you want to improve", height=240,
                               placeholder="Paste a paragraph, article or draft here.")
    improve_action = st.selectbox("What should LlamaWrite do?", [
        "Improve clarity and flow", "Fix grammar and spelling",
        "Make it more concise", "Make it more professional",
        "Make it friendlier", "Expand with useful detail",
        "Rewrite while preserving meaning"
    ])
    if st.button("✨ Improve text", type="primary", use_container_width=True):
        if len(source_text.strip()) < 20:
            st.warning("Please paste at least 20 characters.")
        else:
            prompt = f"""Task: {improve_action}

Rewrite the text below. Preserve its meaning and all factual details.
Do not add unsupported claims, statistics or sources.

TEXT:
{source_text.strip()}

Return only the revised text."""
            with st.spinner("Improving your text..."):
                try:
                    output = ask_ai(prompt,
                                    "You are a careful editor. Preserve meaning and do not invent facts.",
                                    1200, 0.45)
                    show_output("Improved text", output, "Improved text")
                    st.success("Text improved.")
                except Exception as exc:
                    st.error(f"Editing failed: {exc}")
    if st.session_state.get("current_kind") == "Improved text":
        st.subheader("Improved version")
        st.markdown(st.session_state.current_output)
        download_controls("Improved text", st.session_state.current_output, "improve_download")

with repurpose_tab:
    original = st.text_area("Paste an article or source content", height=220,
                             placeholder="Paste content to transform into other formats.")
    formats = st.multiselect("Create these formats", [
        "5 social media posts", "LinkedIn post", "Email newsletter",
        "3 short video scripts", "5 headline options", "Short summary"
    ], default=["5 social media posts", "LinkedIn post"])
    if st.button("🔁 Repurpose content", type="primary", use_container_width=True):
        if len(original.strip()) < 50:
            st.warning("Please provide at least 50 characters of source content.")
        elif not formats:
            st.warning("Choose at least one output format.")
        else:
            prompt = f"""Repurpose the source content into these formats: {", ".join(formats)}.
Keep the key message accurate. Do not add facts that are not in the source.
Clearly label each output.

SOURCE CONTENT:
{original.strip()}"""
            with st.spinner("Creating content variations..."):
                try:
                    output = ask_ai(prompt,
                                    "You are a content strategist. Preserve source accuracy and adapt format and tone.",
                                    1300, 0.7)
                    show_output("Repurposed content", output, "Repurposed content")
                    st.success("Content repurposed.")
                except Exception as exc:
                    st.error(f"Repurposing failed: {exc}")
    if st.session_state.get("current_kind") == "Repurposed content":
        st.subheader("Repurposed content")
        st.markdown(st.session_state.current_output)
        download_controls("Repurposed content", st.session_state.current_output, "repurpose_download")

with seo_tab:
    seo_text = st.text_area("Paste an article to check its on-page structure",
                            height=250, placeholder="Paste your article here.")
    if st.button("🔎 Analyze content", use_container_width=True):
        if len(seo_text.strip()) < 30:
            st.warning("Please paste a longer article.")
        else:
            words = word_count(seo_text)
            headings = len(re.findall(r"(?m)^#{1,3}\s+", seo_text))
            paragraphs = len([p for p in seo_text.split("\n\n") if p.strip()])
            keywords = extract_keywords(seo_text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Word count", words)
            c2.metric("Headings detected", headings)
            c3.metric("Paragraphs", paragraphs)
            st.markdown("**Frequent terms (not a keyword ranking):**")
            if keywords:
                st.write(", ".join(f"{word} ({count})" for word, count in keywords))
            else:
                st.info("No useful keywords detected.")
            st.info("This is a basic text-structure check, not a live Google ranking or SEO audit.")

with history_tab:
    st.subheader("Recent work in this session")
    history = st.session_state.get("history", [])
    if not history:
        st.info("Generated documents will appear here during this browser session.")
    else:
        for index, item in enumerate(history):
            with st.expander(f"{item['title']} · {item['created']}"):
                st.caption(item["kind"])
                st.markdown(item["body"])
                download_controls(item["title"], item["body"], f"history_{index}")

st.divider()
st.caption("LlamaWrite AI · Verify important facts and sources before publishing AI-generated content.")

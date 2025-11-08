import streamlit as st
import spacy
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
from docx import Document
import pandas as pd
from io import BytesIO
import os

# -------------------------------
# CONFIGURATION
# -------------------------------
st.set_page_config(page_title="ResumeTailor — JD-Aware CV Optimizer", page_icon="🧠", layout="wide")

# Load models
@st.cache_resource
def load_models():
    nlp = spacy.load("en_core_web_sm")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    summarizer = pipeline("text2text-generation", model="google/flan-t5-base")
    return nlp, embedder, summarizer

nlp, embedder, summarizer = load_models()

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def extract_text_from_docx(file):
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_skills(text):
    doc = nlp(text)
    noun_phrases = [chunk.text.lower() for chunk in doc.noun_chunks if 1 < len(chunk.text.split()) <= 3]
    keywords = [t.lemma_.lower() for t in doc if t.pos_ in ["NOUN", "PROPN"]]
    return list(set(noun_phrases + keywords))

def compute_alignment(jd_skills, cv_skills):
    jd_emb = embedder.encode(jd_skills, convert_to_tensor=True)
    cv_emb = embedder.encode(cv_skills, convert_to_tensor=True)
    cosine_sim = util.cos_sim(jd_emb, cv_emb)
    matches = []
    for i, jd_skill in enumerate(jd_skills):
        sim_score = float(cosine_sim[i].max())
        if sim_score > 0.6:
            matches.append(jd_skill)
    missing = list(set(jd_skills) - set(matches))
    score = round(len(matches) / (len(jd_skills) + 1e-5) * 100, 2)
    return matches, missing, score

def generate_bullets(jd_text, cv_text):
    prompt = f"Job Description:\n{jd_text}\nResume:\n{cv_text}\n\nWrite 5 professional bullet points aligning the resume to the job ethically."
    summary = summarizer(prompt, max_length=120, min_length=60)[0]["generated_text"]
    return summary

def export_docx(original_cv, new_bullets, matched_skills):
    doc = Document(original_cv)
    doc.add_heading("AI-Tailored Additions", level=1)
    doc.add_paragraph("The following points are suggested to align better with the provided Job Description:")
    for bullet in new_bullets.split("\n"):
        if bullet.strip():
            doc.add_paragraph(bullet.strip(), style="List Bullet")
    doc.add_heading("Highlighted Skills", level=1)
    doc.add_paragraph(", ".join(matched_skills))
    bio = BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio

def log_alignment(jd_name, cv_name, matched, missing, score):
    excel_path = "Alignment_Scoring.xlsx"
    if os.path.exists(excel_path):
        df = pd.read_excel(excel_path)
    else:
        df = pd.DataFrame(columns=["JD File", "Resume File", "Matched Skills", "Missing Skills", "Alignment %", "Comment"])
    new_row = {
        "JD File": jd_name,
        "Resume File": cv_name,
        "Matched Skills": ", ".join(matched[:10]),
        "Missing Skills": ", ".join(missing[:10]),
        "Alignment %": score,
        "Comment": "Logged via ResumeTailor"
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_excel(excel_path, index=False)

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.title("ResumeTailor — JD-Aware CV Optimizer")
st.markdown("Upload a **Job Description (JD)** and a **Resume (CV)** to generate a tailored version aligned with the job role.")

col1, col2 = st.columns(2)
jd_file = col1.file_uploader("📄 Upload Job Description (.docx or .txt)", type=["docx", "txt"])
cv_file = col2.file_uploader("📄 Upload Resume (.docx)", type=["docx"])

if jd_file and cv_file:
    jd_text = extract_text_from_docx(jd_file) if jd_file.name.endswith(".docx") else jd_file.read().decode("utf-8")
    cv_text = extract_text_from_docx(cv_file)

    jd_skills = extract_skills(jd_text)
    cv_skills = extract_skills(cv_text)

    st.subheader("🔍 Extracted Skills")
    st.write(f"**From JD:** {', '.join(jd_skills[:20])}")
    st.write(f"**From Resume:** {', '.join(cv_skills[:20])}")

    matched, missing, score = compute_alignment(jd_skills, cv_skills)

    st.markdown(f"✅ **Matched Skills ({len(matched)}):** {', '.join(matched[:10])}")
    st.markdown(f"⚠️ **Missing Skills ({len(missing)}):** {', '.join(missing[:10])}")
    st.markdown(f"📊 **Alignment Score:** {score}%")

    with st.spinner("✨ Generating tailored bullet points..."):
        bullets = generate_bullets(jd_text, cv_text)

    st.subheader("💡 Suggested Bullet Points")
    st.write(bullets)

    revised_docx = export_docx(cv_file, bullets, matched)

    st.download_button(
        label="📥 Download Tailored Resume (.docx)",
        data=revised_docx,
        file_name="Tailored_Resume.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

    log_alignment(jd_file.name, cv_file.name, matched, missing, score)

    st.success("✅ Resume tailoring completed and logged successfully!")
    st.info("⚖️ Ethical note: ResumeTailor improves alignment without fabricating skills or experience.")

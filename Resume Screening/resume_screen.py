import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===== PAGE CONFIG =====
st.set_page_config(page_title="AI Resume Screener", layout="wide")

# ===== CUSTOM CSS (PRO UI) =====
st.markdown("""
    <style>
    body {
        background-color: #0f172a;
    }
    .main {
        background-color: #0f172a;
        color: white;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6366f1, #06b6d4);
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    .score {
        font-size: 40px;
        font-weight: bold;
        color: #22c55e;
    }
    </style>
""", unsafe_allow_html=True)

# ===== HEADER =====
st.title("🤖 AI Resume Screening System")
st.write("Match resumes with job descriptions instantly 🚀")

# ===== FILE UPLOAD =====
col1, col2 = st.columns(2)

with col1:
    resume_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])

with col2:
    job_desc = st.text_area("💼 Paste Your Job Description")

# ===== FUNCTION TO READ PDF =====
def extract_text(file):
    text = ""
    reader = PdfReader(file)
    for page in reader.pages:
        text += page.extract_text()
    return text

# ===== PROCESS BUTTON =====
if st.button("Analyze Resume"):

    if resume_file and job_desc:
        resume_text = extract_text(resume_file)

        # TF-IDF
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([resume_text, job_desc])

        score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

        percentage = round(score * 100, 2)

        # ===== RESULT UI =====
        st.markdown("---")
        st.subheader("📊 Match Result")

        st.markdown(f"<div class='score'>{percentage}% Match</div>", unsafe_allow_html=True)

        if percentage > 70:
            st.success("✅ Strong Match")
        elif percentage > 40:
            st.warning("⚠️ متوسط Match")
        else:
            st.error("❌ Low Match")

    else:
        st.error("Please upload resume and job description")
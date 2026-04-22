import streamlit as st
from groq import Groq
from pypdf import PdfReader

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Fake News Detector AI",
    layout="wide"
)

st.markdown("""
# 🧠 Fake News Detection System
### AI-Powered News Verification Tool
""")

st.info("Upload a news article or paste text. The AI will analyze credibility, bias, and misinformation patterns.")

# -----------------------------
# GROQ CLIENT
# -----------------------------
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# -----------------------------
# PDF TEXT EXTRACTION
# -----------------------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# -----------------------------
# PROMPT ENGINE
# -----------------------------
def build_prompt(text):
    return f"""
You are an advanced AI fact-checking system.

Analyze the following news content:

{text}

TASK:
1. Classify: REAL / FAKE / MISLEADING
2. Give confidence score (0-100%)
3. Identify bias or emotional manipulation
4. Highlight suspicious claims
5. Provide reasoning

IMPORTANT:
You are NOT using internet. You analyze language, logic, and writing patterns.

FORMAT:
Classification:
Confidence Score:
Risk Level:
Reason:
Issues Found:
"""

# -----------------------------
# AI FUNCTION
# -----------------------------
def analyze_news(text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": build_prompt(text)}],
        temperature=0.3
    )
    return response.choices[0].message.content

# -----------------------------
# UI TABS
# -----------------------------
tab1, tab2 = st.tabs(["📝 Paste News", "📄 Upload PDF"])

news_text = ""

with tab1:
    news_text = st.text_area("Enter News Text", height=250)

with tab2:
    uploaded_file = st.file_uploader("Upload News PDF", type=["pdf"])
    if uploaded_file:
        news_text = extract_text_from_pdf(uploaded_file)
        st.success("PDF Loaded Successfully")
        st.text_area("Extracted Text", news_text, height=200)

# -----------------------------
# VERIFICATION INFO
# -----------------------------
st.markdown("## 🔍 How This System Works")

st.warning("""
This system does NOT use live internet data.

It verifies news using:
- Language pattern analysis
- Logical consistency checking
- Bias detection
- Emotional manipulation detection
- AI reasoning model evaluation
""")

# -----------------------------
# ANALYZE BUTTON
# -----------------------------
if st.button("🚀 Analyze News"):

    if news_text.strip() == "":
        st.error("Please enter or upload news first")

    else:
        with st.spinner("Analyzing news using AI..."):

            result = analyze_news(news_text)

        st.success("Analysis Complete")

        st.markdown("## 📊 AI Report")
        st.text_area("Result", result, height=300)

        # -------------------------
        # DOWNLOAD REPORT
        # -------------------------
        st.download_button(
            label="Download Report",
            data=result,
            file_name="fake_news_report.txt",
            mime="text/plain"
        )

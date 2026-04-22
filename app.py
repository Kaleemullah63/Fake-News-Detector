import streamlit as st
from groq import Groq
from PyPDF2 import PdfReader

# -----------------------------
# PAGE CONFIG (NEW UI STYLE)
# -----------------------------
st.set_page_config(
    page_title="Fake News Detector AI",
    layout="wide"
)

# Header UI
st.markdown("""
# 🧠 Fake News Detection AI System
### Verify News Credibility using Artificial Intelligence
""")

st.info("This system analyzes news text/PDF using AI reasoning, linguistic patterns, and factual consistency checks.")

# -----------------------------
# SIDEBAR (CONTROL PANEL)
# -----------------------------
st.sidebar.title("🔧 Control Panel")

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# -----------------------------
# PDF READER
# -----------------------------
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# -----------------------------
# PROMPT ENGINE
# -----------------------------
def build_prompt(text):
    return f"""
You are a professional fact-checking AI system.

Analyze the following news content and determine its credibility.

NEWS CONTENT:
{text}

TASK:
1. Classify as: REAL / FAKE / MISLEADING
2. Provide confidence score (0-100%)
3. Identify misleading parts if any
4. Detect emotional manipulation or bias
5. Explain reasoning clearly

IMPORTANT:
You are NOT browsing the internet. You are analyzing writing patterns, logic consistency, and factual structure.

OUTPUT FORMAT:
Classification:
Confidence Score:
Risk Level:
Key Reason:
Detected Issues:
"""

# -----------------------------
# AI FUNCTION
# -----------------------------
def analyze(text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": build_prompt(text)}],
        temperature=0.3
    )
    return response.choices[0].message.content

# -----------------------------
# MAIN UI TABS
# -----------------------------
tab1, tab2 = st.tabs(["📝 Paste News", "📄 Upload PDF"])

news_text = ""

with tab1:
    news_text = st.text_area("Enter News Article Here", height=250)

with tab2:
    file = st.file_uploader("Upload News PDF", type=["pdf"])
    if file:
        news_text = extract_text(file)
        st.success("PDF Loaded Successfully")
        st.text_area("Extracted Content", news_text, height=200)

# -----------------------------
# VERIFICATION INFO PANEL
# -----------------------------
st.markdown("## 🔍 How This System Verifies News")

st.warning("""
This AI does NOT access live internet.

It verifies news using:
- Language analysis
- Logical consistency
- Bias detection
- Emotional manipulation signals
- Factual structure patterns
""")

# -----------------------------
# ANALYZE BUTTON
# -----------------------------
if st.button("🚀 Analyze News"):

    if news_text.strip() == "":
        st.error("Please enter or upload news first")

    else:
        with st.spinner("AI is analyzing the news..."):

            result = analyze(news_text)

        st.success("Analysis Complete")

        # RESULT BOX
        st.markdown("## 📊 Analysis Report")
        st.text_area("Result", result, height=300)

        # EXTRA EXPLANATION SECTION
        st.markdown("## 🧠 Verification Method Used")
        st.info("""
AI evaluated:
✔ Writing patterns  
✔ Logical consistency  
✔ Emotional tone  
✔ Bias indicators  
✔ Claim strength  
""")

        # DOWNLOAD
        st.download_button(
            "Download Report",
            result,
            file_name="fake_news_report.txt"
        )

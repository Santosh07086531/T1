import streamlit as st
import pandas as pd
import re
import os
from pypdf import PdfReader

# --- ML Imports ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Resume - JD Matcher",
    page_icon="💼",
    layout="wide"
)

# --- Helper Text Cleaning Function ---
def clean_text(text):
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'[\r\n\t]+', ' ', text)  # Remove newlines & tabs
    text = re.sub(r'[^\w\s\.\,\-\@\:\/]', '', text)  # Drop special characters
    text = re.sub(r'\s+', ' ', text).strip()  # Normalize whitespace
    return text

# --- Real TF-IDF Inference Engine ---
def calculate_match(resume, jd):
    cleaned_resume = clean_text(resume)
    cleaned_jd = clean_text(jd)
    
    if not cleaned_resume or not cleaned_jd:
        return 0.0, []
        
    # Initialize a TF-IDF vectorizer filtering out generic stop words
    vectorizer = TfidfVectorizer(stop_words='english')
    
    try:
        # Fit and transform the texts into numerical vectors
        tfidf_matrix = vectorizer.fit_transform([cleaned_resume, cleaned_jd])
        
        # Calculate Cosine Similarity between the first vector (Resume) and second vector (JD)
        score_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
        score = float(score_matrix[0][0])
        
        # --- Feature Extraction to discover overlapping concepts ---
        feature_names = vectorizer.get_feature_names_out()
        
        # Extract numerical weights assigned to words in both contexts
        resume_vector = tfidf_matrix[0].toarray()[0]
        jd_vector = tfidf_matrix[1].toarray()[0]
        
        # Multiply weights together to identify words high in importance across BOTH documents
        shared_importance = resume_vector * jd_vector
        
        # Sort indices by highest overlapping weights
        top_indices = shared_importance.argsort()[::-1]
        
        # Extract the top 6 most contextually relevant intersecting skill keywords
        important_keywords = []
        for index in top_indices:
            if shared_importance[index] > 0 and len(important_keywords) < 6:
                # Discard numeric sequences, keeping pure background domain strings
                word = feature_names[index]
                if not word.isdigit():
                    important_keywords.append(word)
                    
        return score, important_keywords

    except Exception as e:
        # Catch exceptions if texts are structurally blank or contain only stop words
        return 0.0, []

# --- UI Setup ---
st.title("💼 AI Resume & Job Description Matching Tool")
st.markdown("Upload a resume and paste a job description to check candidate compatibility score using mathematical TF-IDF context vectors.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Candidate Resume")
    resume_input_type = st.radio("Choose input method for Resume:", ("Paste Text", "Upload File"))
    
    resume_text = ""
    if resume_input_type == "Paste Text":
        resume_text = st.text_area("Paste Resume Text Here:", height=300, placeholder="John Doe... Experienced Python Engineer...")
    else:
        uploaded_file = st.file_uploader("Choose a text or PDF file", type=["txt", "pdf"])
        if uploaded_file is not None:
            if uploaded_file.name.endswith('.txt'):
                resume_text = str(uploaded_file.read(), "utf-8")
                st.success("Text Resume loaded successfully!")
            elif uploaded_file.name.endswith('.pdf'):
                try:
                    pdf_reader = PdfReader(uploaded_file)
                    parsed_pages = []
                    for page in pdf_reader.pages:
                        text_content = page.extract_text()
                        if text_content:
                            parsed_pages.append(text_content)
                    resume_text = " ".join(parsed_pages)
                    
                    if resume_text.strip():
                        st.success("PDF Resume parsed successfully!")
                    else:
                        st.error("Could not extract legible text from this PDF file. It might be a scanned image.")
                except Exception as e:
                    st.error(f"Error parsing PDF file: {e}")

with col2:
    st.subheader("2. Job Description (JD)")
    st.markdown("<br>", unsafe_allow_html=True) 
    jd_text = st.text_area("Paste Job Description Here:", height=300, placeholder="We are looking for a Python Engineer skilled in machine learning...")

# --- Trigger Action ---
st.markdown("---")
if st.button("Analyze Match", type="primary", use_container_width=True):
    if not resume_text.strip():
        st.error("Please provide a Resume before running the analysis.")
    elif not jd_text.strip():
        st.error("Please provide a Job Description before running the analysis.")
    else:
        with st.spinner("Calculating vector space distances and aligning competencies..."):
            match_percentage, key_skills = calculate_match(resume_text, jd_text)
            
            st.success("Analysis Complete!")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.metric(label="Overall Match Score", value=f"{match_percentage * 100:.1f}%")
                
                # Dynamic matching evaluation boundaries scaled to mathematical Cosine Similarity bounds
                if match_percentage >= 0.55:
                    st.info("🔥 **Strong Fit**: This candidate highly aligns with your core requirements.")
                elif match_percentage >= 0.25:
                    st.warning("⚠️ **Moderate Fit**: Candidate lacks some specific keywords or secondary skills.")
                else:
                    st.error("❌ **Low Fit**: Significant skill mismatch identified.")
            
            with res_col2:
                st.subheader("Key Overlapping Concepts")
                if key_skills:
                    st.write("Highest importance overlapping terminology extracted via TF-IDF metrics:")
                    tags_html = "".join([f"<span style='background-color:#0e1117; padding:5px 10px; margin:5px; border-radius:5px; border:1px solid #4d4d4d; display:inline-block; font-weight:bold;'>{skill}</span>" for skill in key_skills])
                    st.markdown(tags_html, unsafe_allow_html=True)
                else:
                    st.write("No strong contextual matching keywords found between both profiles.")

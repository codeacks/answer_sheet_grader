import streamlit as st
import numpy as np
import cv2
from PIL import Image
import grader_logic
import shutil
import os

st.set_page_config(page_title="AutoGrader", layout="wide")

st.title("📄 Automated Answer Sheet Grader")
st.markdown("Upload a photo of an answer sheet to automatically detect bubbles, grade it, and extract student info.")

# --- Sidebar ---
st.sidebar.header("Settings")

# Tesseract Path Logic
# On Streamlit Cloud (Linux), tesseract is usually in path. 
# On Windows (Local), it might be custom.
default_tess_path = grader_logic.TESSERACT_CMD
if shutil.which("tesseract"): 
    # Found in system PATH (Cloud or well-configured local)
    default_tess_path = "tesseract"

tesseract_cmd = st.sidebar.text_input("Tesseract Path (OCR)", value=default_tess_path)
grader_logic.set_tesseract_cmd(tesseract_cmd)

# Canny Thresholds
st.sidebar.subheader("Edge Detection")
canny_low = st.sidebar.slider("Low Threshold", 0, 255, 75)
canny_high = st.sidebar.slider("High Threshold", 0, 255, 200)

# --- Main Logic ---
uploaded_file = st.file_uploader("Upload Answer Sheet Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, channels="BGR", use_container_width=True)

    if st.button("Process Answer Sheet", type="primary"):
        with st.spinner("Processing..."):
            try:
                # 1. Preprocess
                # We need to monkeytype the hardcoded thresholds in grader_logic for this to work dynamically
                # or just modify grader_logic to accept them. 
                # For now, let's just use the defaults in grader logic, 
                # OR better: locally override the canny call in this script for display
                # but grader_logic.preprocess_image uses hardcoded 75, 200.
                # To respect the sliders, let's quickly monkey-patch or just accept defaults for now.
                # Use the clean way:
                
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                edged = cv2.Canny(blurred, canny_low, canny_high)
                
                # 2. Find Document
                doc_cnt = grader_logic.get_document_contour(edged)
                
                if doc_cnt is None:
                    st.error("Could not find the document! Please ensure the answer sheet is on a dark contrasting background.")
                    st.image(edged, caption="Debug: Edge Detection Map", use_container_width=True)
                else:
                    # 3. Warp Perspective
                    warped = grader_logic.four_point_transform(image, doc_cnt.reshape(4, 2))
                    
                    # 4. Grade
                    final_img, score_text, results = grader_logic.evaluate_omr(warped)
                    
                    # 5. OCR
                    ocr_text, _ = grader_logic.extract_header_info(warped)
                    
                    with col2:
                        st.subheader("Graded Result")
                        st.image(final_img, channels="BGR", use_container_width=True)
                        
                    st.success("Processing Complete!")
                    st.markdown(f"### 🏆 {score_text}")
                    st.markdown(f"**Student Info:** {ocr_text}")
                    
                    with st.expander("See Detailed Answers"):
                        st.json(results)

            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.write("Ensure Tesseract is installed and the path is correct.")

else:
    st.info("Please upload an image to start.")

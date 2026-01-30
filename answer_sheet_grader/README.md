# Automated Answer Sheet Grader & Scanner

This is a Python application that scans answer sheets, grades them using Optical Mark Recognition (OMR), and extracts student details using OCR.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Install Tesseract-OCR**:
    -   Download and install Tesseract from: [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
    -   Note the installation path (default: `C:\Program Files\Tesseract-OCR\tesseract.exe`).
    -   If you installed it elsewhere, copy the path.

## How to Run

1.  Run the application:
    ```bash
    python main.py
    ```

2.  **Using the App**:
    -   **Load Image**: Click the button to select an image of an answer sheet.
    -   **Settings**: 
        -   Under the sidebar, you can adjust the **Canny Edge Thresholds** if the document isn't being detected correctly.
        -   **Tesseract Path**: Paste your Tesseract executable path here if it's different from the default.
    -   **Process**: Click "Process Image".
    -   **Results**:
        -   View the "Final Result" tab to see the graded paper with overlay.
        -   Check the status box below the image for the specific score and extracted student name.

## Troubleshooting

-   **Document not found**: Ensure the answer sheet is on a contrasting background (e.g., white paper on a dark table) so the edges are clear.
-   **Tesseract not found**: Make sure the path in the sidebar input box points exactly to `tesseract.exe`.

## 🌐 Web App & Deployment

This project includes a **web interface** compatible with Streamlit Cloud.

### Run Web App Locally
1.  Install Streamlit: `pip install streamlit`
2.  Run:
    ```bash
    streamlit run streamlit_app.py
    ```

### Deploy to Streamlit Cloud (Free)
1.  Upload this code to a **GitHub repository**.
2.  Go to [share.streamlit.io](https://share.streamlit.io).
3.  Connect your GitHub and select this repository.
4.  **Important**: Streamlit Cloud will automatically detect `packages.txt` and install `tesseract-ocr`.
5.  Click **Deploy**!


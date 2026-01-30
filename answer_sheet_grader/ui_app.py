import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
import threading
import grader_logic

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AutoGrader & Scanner")
        self.geometry("1100x700")

        # Layout Setup
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Variables
        self.original_image = None
        self.processed_result = None
        self.current_cv_image = None # Stores loaded cv2 image
        
        # --- Sidebar ---
        self.sidebar_frame = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(8, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="AutoGrader", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.btn_load = ctk.CTkButton(self.sidebar_frame, text="Load Image", command=self.load_image_event)
        self.btn_load.grid(row=1, column=0, padx=20, pady=10)

        # Settings
        self.settings_label = ctk.CTkLabel(self.sidebar_frame, text="Settings:", anchor="w")
        self.settings_label.grid(row=2, column=0, padx=20, pady=(20,0))
        
        self.lbl_canny = ctk.CTkLabel(self.sidebar_frame, text="Canny Edge Thresholds")
        self.lbl_canny.grid(row=3, column=0, padx=20, pady=(10,0))
        
        self.slider_low = ctk.CTkSlider(self.sidebar_frame, from_=0, to=255, number_of_steps=255)
        self.slider_low.set(75)
        self.slider_low.grid(row=4, column=0, padx=20, pady=(0, 10))
        
        self.slider_high = ctk.CTkSlider(self.sidebar_frame, from_=0, to=255, number_of_steps=255)
        self.slider_high.set(200)
        self.slider_high.grid(row=5, column=0, padx=20, pady=(0, 10))

        self.lbl_tesseract = ctk.CTkLabel(self.sidebar_frame, text="Tesseract Path:")
        self.lbl_tesseract.grid(row=6, column=0, padx=20, pady=(10,0))
        
        self.entry_tesseract = ctk.CTkEntry(self.sidebar_frame, placeholder_text="Path to tesseract.exe")
        self.entry_tesseract.insert(0, grader_logic.TESSERACT_CMD)
        self.entry_tesseract.grid(row=7, column=0, padx=20, pady=5)

        self.btn_process = ctk.CTkButton(self.sidebar_frame, text="Process Image", fg_color="green", hover_color="darkgreen", command=self.start_process_thread)
        self.btn_process.grid(row=8, column=0, padx=20, pady=20, sticky="s")

        # --- Main Area ---
        self.main_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)
        
        self.tabview = ctk.CTkTabview(self.main_frame, width=800, height=600)
        self.tabview.grid(row=0, column=0, sticky="nsew")
        
        self.tab_orig = self.tabview.add("Original")
        self.tab_edges = self.tabview.add("Edge Detection")
        self.tab_res = self.tabview.add("Final Result")
        
        # Configure tabs to center content
        for tab in [self.tab_orig, self.tab_edges, self.tab_res]:
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)

        # Image Labels (Placeholders)
        self.lbl_img_orig = ctk.CTkLabel(self.tab_orig, text="No Image Loaded")
        self.lbl_img_orig.grid(row=0, column=0)
        
        self.lbl_img_edge = ctk.CTkLabel(self.tab_edges, text="No Processed Edges")
        self.lbl_img_edge.grid(row=0, column=0)
        
        self.lbl_img_res = ctk.CTkLabel(self.tab_res, text="No Result Yet")
        self.lbl_img_res.grid(row=0, column=0)
        
        # Info Box (for OCR text and Score)
        self.info_box = ctk.CTkTextbox(self.main_frame, height=100)
        self.info_box.grid(row=1, column=0, sticky="ew", pady=(10,0))
        self.info_box.insert("0.0", "Status: Ready")

    def load_image_event(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg *.bmp")])
        if file_path:
            self.current_cv_image = cv2.imread(file_path)
            if self.current_cv_image is None:
                messagebox.showerror("Error", "Could not load image.")
                return
            
            # Display Original
            self.display_image(self.current_cv_image, self.lbl_img_orig)
            self.info_box.delete("0.0", "end")
            self.info_box.insert("0.0", f"Loaded: {os.path.basename(file_path)}\n")
            self.tabview.set("Original")

    def start_process_thread(self):
        if self.current_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        # Update Tesseract Path
        t_path = self.entry_tesseract.get()
        if os.path.exists(t_path):
            grader_logic.set_tesseract_cmd(t_path)
        else:
            self.info_box.insert("end", f"Warning: Tesseract path not found: {t_path}. OCR might fail.\n")
            
        # Run in thread to not freeze UI
        threading.Thread(target=self.process_pipeline).start()

    def process_pipeline(self):
        try:
            self.info_box.insert("end", "Processing...\n")
            
            # 1. Preprocessing
            gray, edged = grader_logic.preprocess_image(self.current_cv_image)
            self.display_image(edged, self.lbl_img_edge)
            
            # 2. Find Document
            doc_cnt = grader_logic.get_document_contour(edged)
            
            if doc_cnt is None:
                self.info_box.insert("end", "Error: Could not find document contour. Try adjusting lighting or background.\n")
                return

            # 3. Warp Perspective
            warped = grader_logic.four_point_transform(self.current_cv_image, doc_cnt.reshape(4, 2))
            
            # 4. Grading (OMR)
            # Resize warped for consistent OMR processing usually, but here we keep as is.
            final_img, score_text, results = grader_logic.evaluate_omr(warped)
            
            # 5. OCR Header
            ocr_text, roi = grader_logic.extract_header_info(warped)

            # Display Result
            self.display_image(final_img, self.lbl_img_res)
            self.tabview.set("Final Result")
            
            # Update Info
            log = f"\n--- RESULTS ---\n{score_text}\n"
            log += f"Student Info (OCR): {ocr_text}\n"
            log += "Detailed Answers: " + str(results) + "\n"
            
            self.info_box.insert("end", log)
            
        except Exception as e:
            self.info_box.insert("end", f"Error during processing: {str(e)}\n")
            print(e)

    def display_image(self, cv_img, label_widget):
        # Convert CV image to PIL
        color_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(color_img)
        
        # Resize to fit tab viewing area (approx)
        w, h = pil_img.size
        max_h = 500
        if h > max_h:
            ratio = max_h / h
            new_w = int(w * ratio)
            pil_img = pil_img.resize((new_w, max_h), Image.Resampling.LANCZOS)
            
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
        label_widget.configure(image=ctk_img, text="")
        label_widget.image = ctk_img # Keep reference

if __name__ == "__main__":
    app = App()
    app.mainloop()

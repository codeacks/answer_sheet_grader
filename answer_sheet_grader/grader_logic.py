import cv2
import numpy as np
import pytesseract

# Default path for Tesseract, can be overridden
TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

def set_tesseract_cmd(path):
    """Update tesseract command path dynamically."""
    global TESSERACT_CMD
    TESSERACT_CMD = path
    pytesseract.pytesseract.tesseract_cmd = path

def preprocess_image(image):
    """
    Convert to grayscale, blur, and detect edges.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Use auto-canny or fixed thresholds. Fixed is safer for general document scanning/paper.
    edged = cv2.Canny(blurred, 75, 200)
    return gray, edged

def get_document_contour(edged_image):
    """
    Find the largest 4-point contour assumed to be the document.
    """
    cnts = cv2.findContours(edged_image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    
    if not cnts:
        return None

    # Sort by area, descending
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        # If we have 4 points, we found our document
        if len(approx) == 4:
            return approx
            
    return None

def order_points(pts):
    """
    Order points: top-left, top-right, bottom-right, bottom-left
    """
    rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)] # TL
    rect[2] = pts[np.argmax(s)] # BR

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # TR
    rect[3] = pts[np.argmax(diff)] # BL

    return rect

def four_point_transform(image, pts):
    """
    Apply perspective transform to flatten the document.
    """
    rect = order_points(pts.reshape(4, 2))
    (tl, tr, br, bl) = rect

    # Compute width of new image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # Compute height of new image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped

def sort_contours(cnts, method="left-to-right"):
    """
    Sort contours based on the provided method.
    """
    reverse = False
    i = 0
    if method == "right-to-left" or method == "bottom-to-top":
        reverse = True
    if method == "top-to-bottom" or method == "bottom-to-top":
        i = 1 # Use y-coordinate
    
    boundingBoxes = [cv2.boundingRect(c) for c in cnts]
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes),
                                        key=lambda b: b[1][i], reverse=reverse))
    return (cnts, boundingBoxes)

def evaluate_omr(warped, answer_key=None):
    """
    Detect bubbles, determine which is marked, and grade against an answer key.
    If answer_key is None, assume a default 5-question key just for demo.
    
    Returns: 
        processed_image: Warped image with grading overlay
        score_text: String showing score
        questions_data: List of detected answers
    """
    # 1. Binarize
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(warped_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    # 2. Find contours
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    
    questionCnts = []

    # 3. Filter for bubbles
    # Heuristic: Area shouldn't be too small or too big. Aspect ratio ~1.
    h, w = warped.shape[:2]
    min_area = (w * h) * 0.0005 # Relative size approx
    max_area = (w * h) * 0.01

    for c in cnts:
        (x, y, w_b, h_b) = cv2.boundingRect(c)
        ar = w_b / float(h_b)
        area = cv2.contourArea(c)

        if w_b >= 20 and h_b >= 20 and ar >= 0.9 and ar <= 1.1:
            questionCnts.append(c)

    # If no bubbles found, just return original warped
    if not questionCnts:
        return warped, "No bubbles detected", {}

    # 4. Sort bubbles
    # Sort top-to-bottom to isolate rows
    questionCnts = sort_contours(questionCnts, method="top-to-bottom")[0]

    # Determine number of questions. Assume 5 choices (A-E) per row for this generic solver.
    # We will attempt to dynamic batching if possible, but let's assume 5 bubbles per question.
    # A robust way is to sort by Y and cluster them.
    # For this simplified demo, we'll just process them in chunks of 5 if the total count is divisible by 5.
    
    bubbles_per_qn = 5
    total_qns = len(questionCnts) // bubbles_per_qn
    
    if answer_key is None:
        # Generate a dummy key: 0->A, 1->B, ...
        answer_key = {i: (i % 5) for i in range(total_qns)}

    correct = 0
    results = {} # {qn_index: (marked_index, is_correct)}
    
    # Create an output image to draw on
    output_img = warped.copy()

    # Loop over every row of bubbles
    for (q, i) in enumerate(range(0, len(questionCnts), bubbles_per_qn)):
        # Get the row
        cnts_row = sort_contours(questionCnts[i:i + bubbles_per_qn], method="left-to-right")[0]
        
        # Find which bubble is filled
        bubbled = None
        max_pixels = -1
        
        # Check each bubble in the row
        row_choice_stats = []
        for (j, c) in enumerate(cnts_row):
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            
            # Count non-zero pixels in the mask region of the thresholded image
            mask = cv2.bitwise_and(thresh, thresh, mask=mask)
            total = cv2.countNonZero(mask)
            row_choice_stats.append(total)

            if total > max_pixels:
                max_pixels = total
                bubbled = j

        # Check if response is valid (simple threshold check could be added here)
        # Compare with key
        color = (0, 0, 255) # Red for wrong
        k = answer_key.get(q, -1)
        
        if k == bubbled:
            color = (0, 255, 0) # Green for correct
            correct += 1
            
        results[q] = (bubbled, k == bubbled)
        
        # Draw the contour of the bubbled answer
        if bubbled is not None and bubbled < len(cnts_row):
            cv2.drawContours(output_img, [cnts_row[bubbled]], -1, color, 3)

    score_text = f"Score: {correct} / {total_qns}"
    cv2.putText(output_img, score_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    
    return output_img, score_text, results

def extract_header_info(warped):
    """
    Extract text from the top 15% of the document.
    """
    h, w = warped.shape[:2]
    # Crop top 15%
    roi = warped[0:int(h * 0.15), 0:w]
    
    # Preprocess for OCR
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_thresh = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    
    config = "--psm 6" # Assume a single uniform block of text
    text = pytesseract.image_to_string(roi_thresh, config=config)
    
    clean_text = " ".join(text.split())
    return clean_text, roi

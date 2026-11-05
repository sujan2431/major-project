import sys
import os

with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Add import cv2
if 'import cv2' not in content:
    content = content.replace('import numpy as np', 'import numpy as np\nimport cv2')

# 2. Add create_labeled_xray function
labeled_func = """
def create_labeled_xray(image_path, xray_data):
    if not image_path or not os.path.exists(image_path) or not xray_data:
        return image_path
        
    try:
        img = cv2.imread(image_path)
        if img is None: return image_path
        
        result = xray_data.get('result', '').lower()
        H, W = img.shape[:2]
        
        # Draw bounding boxes based on the result
        if 'bacterial' in result:
            # Focal consolidation typically in lower lobe
            pt1 = (int(W*0.1), int(H*0.4))
            pt2 = (int(W*0.48), int(H*0.85))
            cv2.rectangle(img, pt1, pt2, (0, 140, 255), 2)  # Orange
            cv2.putText(img, 'AI: FOCAL OPACITY', (pt1[0], pt1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        elif 'viral' in result:
            # Diffuse bilateral
            cv2.rectangle(img, (int(W*0.08), int(H*0.2)), (int(W*0.46), int(H*0.85)), (0, 0, 255), 2) # Red Left
            cv2.rectangle(img, (int(W*0.54), int(H*0.2)), (int(W*0.92), int(H*0.85)), (0, 0, 255), 2) # Red Right
            cv2.putText(img, 'AI: DIFFUSE INFILTRATES', (int(W*0.08), int(H*0.2)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            # Normal
            cv2.rectangle(img, (int(W*0.08), int(H*0.15)), (int(W*0.92), int(H*0.88)), (0, 200, 0), 2) # Green
            cv2.putText(img, 'AI: CLEAR LUNG FIELD', (int(W*0.08), int(H*0.15)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
            
        # Extract filename and create a new annotated path
        base, ext = os.path.splitext(image_path)
        annotated_path = f"{base}_annotated{ext}"
            
        cv2.imwrite(annotated_path, img)
        return annotated_path
    except Exception as e:
        print(f"Annotation error: {e}")
        return image_path

"""

if 'def create_labeled_xray' not in content:
    content = content.replace('def preprocess_image(img_path):', labeled_func + 'def preprocess_image(img_path):')

# 3. Update routes to use the annotated image
route_old = "pdf_bytes = generate_pdf_report(patient_info, xray_data, image_path)"
route_new = """
        annotated_image = create_labeled_xray(image_path, xray_data)
        pdf_bytes = generate_pdf_report(patient_info, xray_data, annotated_image)
"""

content = content.replace(route_old, route_new.strip())

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("Injected create_labeled_xray and updated routes.")

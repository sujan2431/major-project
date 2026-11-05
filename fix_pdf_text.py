import os

with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix 1: Update the compute_combined_impression texts
old_high_risk = '''        summary = (
            f"Multi-modal screening completed across {len(modalities_run)} method(s): {', '.join(modalities_run)}. "
            f"Significant risk markers were identified: " + " | ".join(reasons) + ". "
            "Prompt evaluation by a licensed physician or pulmonologist is strongly recommended."
        )'''
new_high_risk = '''        summary = (
            "Chest X-Ray analysis indicates a high probability of pneumonia. "
            "Specific AI findings: " + " | ".join(reasons) + ". "
            "Prompt clinical evaluation by a licensed physician or pulmonologist is strongly recommended."
        )'''
content = content.replace(old_high_risk, new_high_risk)

old_med_risk = '''        summary = (
            f"Multi-modal screening completed across {len(modalities_run)} method(s): {', '.join(modalities_run)}. "
            f"Intermediate risk findings were flagged: " + " | ".join(reasons) + ". "
            "Monitoring and doctor consultation are recommended if clinical symptoms persist."
        )'''
new_med_risk = '''        summary = (
            "Chest X-Ray analysis identified intermediate or uncertain risk findings. "
            "Specific AI findings: " + " | ".join(reasons) + ". "
            "Clinical correlation and doctor consultation are recommended if symptoms persist."
        )'''
content = content.replace(old_med_risk, new_med_risk)

old_low_risk = '''        summary = (
            f"Multi-modal screening completed across {len(modalities_run)} method(s): {', '.join(modalities_run)}. "
            f"No elevated pneumonia indicators detected across evaluated inputs: " + " | ".join(reasons) + ". "
            "Maintain routine health monitoring and consult a doctor if new symptoms develop."
        )'''
new_low_risk = '''        summary = (
            "Chest X-Ray analysis did not detect any elevated pneumonia indicators. "
            "Specific AI findings: " + " | ".join(reasons) + ". "
            "Maintain routine health monitoring and consult a doctor if new symptoms develop."
        )'''
content = content.replace(old_low_risk, new_low_risk)


# Fix 2: Correct the Headlines in generate_pdf_report
content = content.replace('"1. Patient Demographic & Test Record"', '"1. Patient Demographics & Test Record"')
content = content.replace('"AI Annotated Chest X-Ray Scan"', '"2. AI Annotated Chest X-Ray Scan"')
content = content.replace('"2. X-Ray Analysis Screening Result"', '"3. X-Ray Analysis Screening Result"')
content = content.replace('"3. AI Clinical Impression"', '"4. AI Clinical Impression"')
content = content.replace('"4. Clinical Recommendations & Next Steps"', '"5. Clinical Recommendations & Next Steps"')

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("PDF text and headlines corrected neatly.")

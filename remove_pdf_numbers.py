import os

with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Remove the numbers from the section titles
content = content.replace('"1. Patient Demographics & Test Record"', '"Patient Demographics & Test Record"')
content = content.replace('"2. AI Annotated Chest X-Ray Scan"', '"AI Annotated Chest X-Ray Scan"')
content = content.replace('"3. X-Ray Analysis Screening Result"', '"X-Ray Analysis Screening Result"')
content = content.replace('"4. AI Clinical Impression"', '"AI Clinical Impression"')
content = content.replace('"5. Clinical Recommendations & Next Steps"', '"Clinical Recommendations & Next Steps"')

# Also catch any old numbering just in case they were left behind
content = content.replace('"1. Patient Demographic & Test Record"', '"Patient Demographic & Test Record"')
content = content.replace('"2. X-Ray Analysis Screening Result"', '"X-Ray Analysis Screening Result"')
content = content.replace('"3. AI Clinical Impression"', '"AI Clinical Impression"')
content = content.replace('"4. Clinical Recommendations & Next Steps"', '"Clinical Recommendations & Next Steps"')

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Numbers removed from PDF section titles.")

"""
cleanup_code.py - Remove duplicate old function body from app.py
"""
with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find lines 1290-1410 which contain the old duplicate function body
# We'll search for the marker lines
start_delete = None
end_delete = None

for i, line in enumerate(lines):
    # The old leftover starts with the bullet point text that shouldn't be in code
    if 'Texture std' in line and 'standard deviation of pixel intensities' in line and start_delete is None:
        start_delete = i
        print(f'Found old fragment start at line {i+1}: {line.rstrip()}')
    # The predict_xray_cnn function is what comes AFTER the old block
    if line.strip().startswith('def predict_xray_cnn(img_path):') and start_delete is not None and end_delete is None:
        end_delete = i
        print(f'Found predict_xray_cnn at line {i+1}')

if start_delete is not None and end_delete is not None:
    print(f'Removing lines {start_delete+1} to {end_delete} ({end_delete - start_delete} lines)')
    new_lines = lines[:start_delete] + ['\n'] + lines[end_delete:]
    with open('app.py', 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    print(f'Done. File now has {len(new_lines)} lines.')
else:
    print(f'Could not find markers: start={start_delete}, end={end_delete}')
    # Debug: show lines around area of interest
    for i in range(1285, min(1310, len(lines))):
        print(f'{i+1}: {lines[i].rstrip()}')

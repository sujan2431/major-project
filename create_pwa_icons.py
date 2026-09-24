import os
from PIL import Image, ImageDraw, ImageFont

icons_dir = r"c:\Users\gowda\OneDrive\Desktop\major project\static\icons"
os.makedirs(icons_dir, exist_ok=True)

def generate_pwa_icon(size, filename, maskable=False):
    # Create RGBA image
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    margin = 0 if maskable else int(size * 0.08)
    corner_radius = int(size * 0.22) if not maskable else 0
    
    # Background gradient or solid dark background with glowing border
    bg_box = [margin, margin, size - margin, size - margin]
    
    if corner_radius > 0:
        draw.rounded_rectangle(bg_box, radius=corner_radius, fill="#0f172a", outline="#3b82f6", width=int(size * 0.03))
    else:
        draw.rectangle([0, 0, size, size], fill="#0f172a")

    # Center circle badge (Glowing cyan/blue)
    cx, cy = size // 2, size // 2
    r = int(size * 0.32)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#1e293b", outline="#06b6d4", width=int(size * 0.025))

    # Draw Lungs Symbol (Left and Right lobes + Trachea)
    lung_fill = "#38bdf8"
    accent_fill = "#06b6d4"

    # Trachea (Center tube)
    t_w = int(size * 0.04)
    t_h = int(size * 0.16)
    draw.rectangle([cx - t_w//2, cy - int(size * 0.22), cx + t_w//2, cy - int(size * 0.06)], fill=lung_fill)
    
    # Bronchi branches
    draw.line([cx - t_w//2, cy - int(size * 0.08), cx - int(size * 0.12), cy - int(size * 0.03)], fill=lung_fill, width=int(size * 0.03))
    draw.line([cx + t_w//2, cy - int(size * 0.08), cx + int(size * 0.12), cy - int(size * 0.03)], fill=lung_fill, width=int(size * 0.03))

    # Left Lung Lobe
    left_box = [cx - int(size * 0.26), cy - int(size * 0.05), cx - int(size * 0.04), cy + int(size * 0.22)]
    draw.rounded_rectangle(left_box, radius=int(size * 0.08), fill=lung_fill)

    # Right Lung Lobe
    right_box = [cx + int(size * 0.04), cy - int(size * 0.05), cx + int(size * 0.26), cy + int(size * 0.22)]
    draw.rounded_rectangle(right_box, radius=int(size * 0.08), fill=lung_fill)

    # AI Heartbeat / Pulse Line overlay across lungs
    pulse_points = [
        (cx - int(size * 0.22), cy + int(size * 0.08)),
        (cx - int(size * 0.10), cy + int(size * 0.08)),
        (cx - int(size * 0.05), cy - int(size * 0.04)),
        (cx, cy + int(size * 0.16)),
        (cx + int(size * 0.05), cy + int(size * 0.02)),
        (cx + int(size * 0.10), cy + int(size * 0.08)),
        (cx + int(size * 0.22), cy + int(size * 0.08)),
    ]
    draw.line(pulse_points, fill="#60a5fa", width=int(size * 0.035), joint="round")

    out_path = os.path.join(icons_dir, filename)
    img.save(out_path, "PNG")
    print(f"Generated {out_path} ({size}x{size})")

generate_pwa_icon(192, "icon-192.png")
generate_pwa_icon(512, "icon-512.png")
generate_pwa_icon(512, "icon-512-maskable.png", maskable=True)
generate_pwa_icon(64, "favicon.png")

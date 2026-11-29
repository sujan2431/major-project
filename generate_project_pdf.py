# =============================================================================
#  generate_project_pdf.py
#  Compiles complete pin-to-pin documentation for PneumoDetect AI into PDF
# =============================================================================

import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, PageBreak
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(1.8 * cm, 28.5 * cm, "PneumoDetect AI — Complete Project Technical Documentation")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(1.8 * cm, 28.3 * cm, 19.2 * cm, 28.3 * cm)

        # Footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(19.2 * cm, 1.2 * cm, page_text)
        self.drawString(1.8 * cm, 1.2 * cm, "Confidential & Academic Major Project Specification")
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(1.8 * cm, 1.5 * cm, 19.2 * cm, 1.5 * cm)
        self.restoreState()


def build_pdf(filename="PneumoDetect_AI_Project_Documentation.pdf"):
    pdf_path = os.path.abspath(filename)
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm
    )

    # Color Palette
    PRIMARY = colors.HexColor("#0f172a")       # Deep Navy
    SECONDARY = colors.HexColor("#1e293b")     # Slate Dark
    ACCENT_BLUE = colors.HexColor("#2563eb")   # Royal Blue
    ACCENT_CYAN = colors.HexColor("#0284c7")   # Deep Cyan
    LIGHT_BG = colors.HexColor("#f8fafc")      # Off-white
    BORDER_COLOR = colors.HexColor("#e2e8f0")  # Light gray
    TEXT_DARK = colors.HexColor("#0f172a")
    TEXT_MUTED = colors.HexColor("#475569")
    SUCCESS = colors.HexColor("#059669")
    WARN_BG = colors.HexColor("#fffbeb")
    WARN_BORDER = colors.HexColor("#f59e0b")

    # Typography / Styles
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        fontName='Helvetica-Bold',
        fontSize=20,
        textColor=colors.white,
        alignment=TA_CENTER,
        leading=24,
        spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        fontName='Helvetica',
        fontSize=10.5,
        textColor=colors.HexColor("#bae6fd"),
        alignment=TA_CENTER,
        leading=14
    )
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        fontName='Helvetica-Bold',
        fontSize=13,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=4,
        leading=17
    )
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        fontName='Helvetica-Bold',
        fontSize=10.5,
        textColor=ACCENT_CYAN,
        spaceBefore=8,
        spaceAfter=3,
        leading=14
    )
    body_style = ParagraphStyle(
        'Body_Custom',
        fontName='Helvetica',
        fontSize=9,
        textColor=TEXT_DARK,
        leading=13.5,
        alignment=TA_JUSTIFY,
        spaceAfter=5
    )
    body_bold = ParagraphStyle(
        'Body_Bold',
        fontName='Helvetica-Bold',
        fontSize=9,
        textColor=TEXT_DARK,
        leading=13.5,
        spaceAfter=5
    )
    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        fontName='Helvetica',
        fontSize=9,
        textColor=TEXT_DARK,
        leading=13.5,
        leftIndent=12,
        spaceAfter=3
    )
    table_cell = ParagraphStyle(
        'TableCell',
        fontName='Helvetica',
        fontSize=8.5,
        textColor=TEXT_DARK,
        leading=11.5
    )
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        fontName='Helvetica-Bold',
        fontSize=8.5,
        textColor=PRIMARY,
        leading=11.5
    )
    table_header = ParagraphStyle(
        'TableHeader',
        fontName='Helvetica-Bold',
        fontSize=8.5,
        textColor=colors.white,
        alignment=TA_CENTER,
        leading=11.5
    )

    story = []

    # =========================================================================
    #  TITLE BANNER
    # =========================================================================
    header_content = [
        [Paragraph("PNEUMODETECT AI", title_style)],
        [Paragraph("Multi-Modal AI-Based Pneumonia Detection & Healthcare Platform", ParagraphStyle('SubSub', fontName='Helvetica-Bold', fontSize=12, textColor=colors.HexColor("#38bdf8"), alignment=TA_CENTER, leading=16))],
        [Spacer(1, 0.15 * cm)],
        [Paragraph("Comprehensive End-to-End Project Technical Specification & Architecture Manual", subtitle_style)]
    ]
    header_table = Table(header_content, colWidths=[17.4 * cm])
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), PRIMARY),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('TOPPADDING', (0, 0), (-1, -1), 14),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 14),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.4 * cm))

    # Meta Info Table
    meta_data = [
        [
            Paragraph("<b>Project Category:</b> Major Project / Academic Defense", table_cell),
            Paragraph("<b>Core Domain:</b> Deep Learning, Computer Vision, Telehealth", table_cell)
        ],
        [
            Paragraph("<b>Primary Architecture:</b> EfficientNetB3 & DenseNet-121", table_cell),
            Paragraph("<b>Web Stack:</b> Python, Flask, WebSockets, PWA", table_cell)
        ],
        [
            Paragraph("<b>Target Diagnosis:</b> Normal vs. Bacterial vs. Viral Pneumonia", table_cell),
            Paragraph("<b>Documentation Status:</b> Verified & Complete", table_cell)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[8.7 * cm, 8.7 * cm])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BG),
        ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.4 * cm))

    # =========================================================================
    #  1. EXECUTIVE SUMMARY & ABSTRACT
    # =========================================================================
    story.append(Paragraph("1. Executive Summary & Abstract", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))
    story.append(Paragraph(
        "<b>PneumoDetect AI</b> is a state-of-the-art diagnostic decision support system designed to assist healthcare professionals and remote clinics in the screening, differentiation, and clinical management of pulmonary pneumonia. While conventional automated diagnostic systems only provide binary detection (Normal vs. Pneumonia), PneumoDetect AI performs <b>3-class differential classification</b> distinguishing between <b>Normal Lungs</b>, <b>Bacterial Pneumonia</b>, and <b>Viral Pneumonia</b> using deep Convolutional Neural Networks.",
        body_style
    ))
    story.append(Paragraph(
        "In addition to radiographic chest X-ray evaluation, the platform integrates <b>acoustic audio feature analysis</b> (evaluating cough and respiratory sound waveforms for adventitious crackles and wheezes), automated <b>PDF diagnostic report generation</b>, an <b>AI-powered health assistant</b> (OpenAI GPT-3.5 with rule fallback), and a complete <b>telemedicine appointment booking & live consultation portal</b> connecting patients directly to verified pulmonologists across India.",
        body_style
    ))

    # =========================================================================
    #  2. CLINICAL SIGNIFICANCE & MOTIVATION
    # =========================================================================
    story.append(Paragraph("2. Clinical Significance & Problem Statement", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))
    story.append(Paragraph(
        "Pneumonia remains the single largest infectious cause of death in children worldwide and places a massive burden on emergency health infrastructures. Traditional clinical diagnosis faces three crucial roadblocks:",
        body_style
    ))
    story.append(Paragraph("• <b>Etiological Ambiguity:</b> Bacterial and viral pneumonia present with identical initial clinical signs (fever, dyspnea, productive cough). However, <i>bacterial pneumonia</i> demands rapid administration of targeted antibiotic regimens (e.g., Amoxicillin-Clavulanate), whereas <i>viral pneumonia</i> requires antiviral and supportive therapy. Inappropriate antibiotic use promotes severe antimicrobial resistance.", bullet_style))
    story.append(Paragraph("• <b>Scarcity of Radiologists:</b> In primary health centers and rural districts, turnaround time for a certified radiologist to read a plain film radiograph can exceed 24–48 hours, causing dangerous treatment delays.", bullet_style))
    story.append(Paragraph("• <b>Multi-Modal Triangulation:</b> Standard practice relies on stethoscope auscultation alongside radiography. PneumoDetect AI mirrors this clinical synergy by combining image analysis with digital stethoscope acoustics.", bullet_style))

    # =========================================================================
    #  3. DEEP LEARNING MODEL SPECIFICATIONS
    # =========================================================================
    story.append(Paragraph("3. Deep Learning Architecture & Training Pipeline", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))
    story.append(Paragraph(
        "The system incorporates two enterprise-grade transfer learning architectures fine-tuned on the standardized Kermany Chest Radiograph dataset containing thousands of expert-labeled samples across 3 classes.",
        body_style
    ))

    model_specs = [
        [
            Paragraph("Model Parameter / Attribute", table_header),
            Paragraph("Primary Model: EfficientNetB3", table_header),
            Paragraph("Secondary Model: DenseNet-121", table_header)
        ],
        [
            Paragraph("<b>File Checkpoint</b>", table_cell_bold),
            Paragraph("efficientnetb3_pneumonia.h5", table_cell),
            Paragraph("densenet121_pneumonia.h5", table_cell)
        ],
        [
            Paragraph("<b>Input Resolution</b>", table_cell_bold),
            Paragraph("300 × 300 × 3 pixels (RGB)", table_cell),
            Paragraph("224 × 224 × 3 pixels (RGB)", table_cell)
        ],
        [
            Paragraph("<b>Architectural Advantage</b>", table_cell_bold),
            Paragraph("Compound scaling balancing network depth, width, and image resolution evenly.", table_cell),
            Paragraph("Dense blocks where each layer receives direct feature maps from all prior layers.", table_cell)
        ],
        [
            Paragraph("<b>Trainable Layers</b>", table_cell_bold),
            Paragraph("All layers unfrozen for domain adaptation", table_cell),
            Paragraph("All 430 layers unfrozen for feature refinement", table_cell)
        ],
        [
            Paragraph("<b>Total Completed Epochs</b>", table_cell_bold),
            Paragraph("<b>32 Epochs</b>", table_cell),
            Paragraph("<b>8 Epochs</b>", table_cell)
        ],
        [
            Paragraph("<b>Training Accuracy / AUC</b>", table_cell_bold),
            Paragraph("~95.4% / AUC 0.994", table_cell),
            Paragraph("83.20% / AUC 0.9581", table_cell)
        ],
        [
            Paragraph("<b>Validation Accuracy / AUC</b>", table_cell_bold),
            Paragraph("<b>78.04%</b> / AUC 0.925", table_cell),
            Paragraph("<b>73.63%</b> / AUC 0.9031", table_cell)
        ],
        [
            Paragraph("<b>Loss Function</b>", table_cell_bold),
            Paragraph("Categorical Crossentropy (Label Smoothing=0.05)", table_cell),
            Paragraph("Categorical Crossentropy (Label Smoothing=0.05)", table_cell)
        ]
    ]
    model_table = Table(model_specs, colWidths=[4.4 * cm, 6.5 * cm, 6.5 * cm])
    model_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(model_table)
    story.append(Spacer(1, 0.3 * cm))

    # =========================================================================
    #  4. RADIOLOGICAL VALIDATION & HEURISTICS
    # =========================================================================
    story.append(Paragraph("4. Computer Vision, Pre-Filtering & OpenCV Annotation", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))
    story.append(Paragraph("• <b>Strict Non-X-Ray Rejection Filter (<code>_is_xray_image</code>):</b> Digital radiographs are near-grayscale with a characteristic low inter-channel variance. The system evaluates mean absolute color differences: <code>avg_diff = (|R-G| + |G-B| + |R-B|) / 3</code>. If variance exceeds threshold (55.0), the uploaded file is flagged as an invalid image, safeguarding against photos of people, animals, or non-medical objects.", bullet_style))
    story.append(Paragraph("• <b>Asymmetry & Consolidation Scoring:</b> In real X-rays, bacterial pneumonia produces dense lobar consolidation (typically asymmetric, affecting one lung lobe). Viral pneumonia causes bilateral interstitial infiltrates. The engine computes regional variance and bilateral left-to-right asymmetries across 3 lung zones (upper, middle, lower).", bullet_style))
    story.append(Paragraph("• <b>OpenCV Automated Annotation:</b> The module dynamically annotates the image file using <code>cv2.rectangle</code> and <code>cv2.putText</code>: Orange bounding boxes for <i>'Focal Opacity'</i> in bacterial cases, Red boxes for <i>'Diffuse Infiltrates'</i> in viral cases, and Green boxes for <i>'Clear Lung Fields'</i> in normal scans.", bullet_style))

    # =========================================================================
    #  5. AUDIO SIGNAL PROCESSING
    # =========================================================================
    story.append(Paragraph("5. Acoustic Signal Processing Pipeline (`audio_analyzer.py`)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))
    story.append(Paragraph(
        "Respiratory sounds provide crucial real-time auscultation data. The audio pipeline leverages the Web Audio API on the client side and Librosa/SciPy on the backend:",
        body_style
    ))
    story.append(Paragraph("• <b>Mel-Frequency Cepstral Coefficients (MFCCs):</b> Extracts 13 spectral coefficients modeling human auditory vocal tract resonances to characterize explosive cough frequency signatures.", bullet_style))
    story.append(Paragraph("• <b>Spectral Centroid & Zero-Crossing Rate:</b> Differentiates high-pitched musical wheezes (indicative of narrowed bronchioles) from low-frequency vesicular airflow.", bullet_style))
    story.append(Paragraph("• <b>Discontinuous Adventitious Sounds (Crackles):</b> Detects rapid transient acoustic spikes caused by the sudden reopening of fluid-filled alveoli, a hallmark of acute pneumonia.", bullet_style))

    # =========================================================================
    #  6. SMART CLINICAL FEATURES & TELEMEDICINE
    # =========================================================================
    story.append(Paragraph("6. Telemedicine, Reporting & Intelligent Clinical Features", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))
    
    features_data = [
        [Paragraph("Feature Component", table_header), Paragraph("Underlying Technology", table_header), Paragraph("Clinical Utility", table_header)],
        [
            Paragraph("<b>Automated PDF Report</b>", table_cell_bold),
            Paragraph("ReportLab Platypus Engine", table_cell),
            Paragraph("Compiles patient info, annotated scan, confidence scores, and next steps into a formal A4 clinical report.", table_cell)
        ],
        [
            Paragraph("<b>Direct Gmail Dispatch</b>", table_cell_bold),
            Paragraph("Python smtplib + MIME", table_cell),
            Paragraph("Transmits PDF report directly as an email attachment to patients or consulting physicians.", table_cell)
        ],
        [
            Paragraph("<b>Doctor Directory & Booking</b>", table_cell_bold),
            Paragraph("REST API + In-memory DB", table_cell),
            Paragraph("40+ verified pulmonologists across India with city filtering, token generation, and printable tickets.", table_cell)
        ],
        [
            Paragraph("<b>Live Tele-Consultation</b>", table_cell_bold),
            Paragraph("Flask-SocketIO (WebSockets)", table_cell),
            Paragraph("Low-latency real-time chat with automated triage physician bot providing immediate guidance.", table_cell)
        ],
        [
            Paragraph("<b>AI Health Assistant</b>", table_cell_bold),
            Paragraph("OpenAI GPT-3.5 + Rule Fallback", table_cell),
            Paragraph("Answers patient queries regarding pneumonia symptoms, prevention, and explains laboratory findings.", table_cell)
        ],
        [
            Paragraph("<b>Desktop / Mobile PWA</b>", table_cell_bold),
            Paragraph("Service Worker + Web Manifest", table_cell),
            Paragraph("Allows single-click installation as a standalone desktop app on Windows/Mac/Android.", table_cell)
        ]
    ]
    feat_table = Table(features_data, colWidths=[4.2 * cm, 4.4 * cm, 8.8 * cm])
    feat_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(feat_table)
    story.append(Spacer(1, 0.3 * cm))

    # =========================================================================
    #  7. COMPLETE FILE STRUCTURE
    # =========================================================================
    story.append(Paragraph("7. Repository Layout & File Mapping", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))

    files_data = [
        [Paragraph("File / Module", table_header), Paragraph("Primary Role & Implementation Details", table_header)],
        [Paragraph("<b>app.py</b>", table_cell_bold), Paragraph("Primary Flask application server, REST endpoints, CNN inference loader, ReportLab PDF builder, SocketIO room events.", table_cell)],
        [Paragraph("<b>audio_analyzer.py</b>", table_cell_bold), Paragraph("Acoustic analysis module using Librosa/SciPy for MFCC feature extraction, crackle/wheeze quantification.", table_cell)],
        [Paragraph("<b>efficientnetb3_pneumonia.h5</b>", table_cell_bold), Paragraph("Primary trained CNN weights (300x300, 3-class pneumonia classifier, 32 epochs fine-tuned).", table_cell)],
        [Paragraph("<b>densenet121_pneumonia.h5</b>", table_cell_bold), Paragraph("Secondary trained DenseNet weights (224x224, 8 epochs fine-tuned, AUC 0.9031).", table_cell)],
        [Paragraph("<b>templates/index.html</b>", table_cell_bold), Paragraph("Main clinical dashboard, drag-and-drop dropzones, interactive results cards, appointment modals.", table_cell)],
        [Paragraph("<b>templates/login.html</b>", table_cell_bold), Paragraph("Role-based login interface (Doctor / Patient) with animated glassmorphism background blobs.", table_cell)],
        [Paragraph("<b>static/css/style.css</b>", table_cell_bold), Paragraph("Comprehensive dark-mode glassmorphism design system with responsive CSS Grid/Flexbox layouts.", table_cell)],
        [Paragraph("<b>static/js/main.js</b>", table_cell_bold), Paragraph("Client-side asynchronous API controller, Web Audio recording triggers, SocketIO chat handler.", table_cell)],
        [Paragraph("<b>start_app.bat</b>", table_cell_bold), Paragraph("One-click Windows batch script activating the Python virtual environment and launching Flask on port 5000.", table_cell)]
    ]
    file_table = Table(files_data, colWidths=[5.4 * cm, 12.0 * cm])
    file_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 4.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(file_table)
    story.append(Spacer(1, 0.3 * cm))

    # =========================================================================
    #  8. VIVA VOCE & TECHNICAL DEFENSE PREPARATION
    # =========================================================================
    story.append(Paragraph("8. Technical Defense & Viva Voce Q&A", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=6))

    story.append(Paragraph("<b>Q1: Why is multi-class classification preferred over simple binary classification?</b>", body_bold))
    story.append(Paragraph("<i>Answer:</i> Binary classification only detects presence of pneumonia. However, bacterial pneumonia requires immediate prescription of antibiotics, while viral pneumonia requires supportive antivirals. Incorrectly prescribing antibiotics for viral cases promotes antibiotic resistance and delays essential supportive treatment.", body_style))

    story.append(Paragraph("<b>Q2: What is the benefit of DenseNet-121 compared to standard CNNs?</b>", body_bold))
    story.append(Paragraph("<i>Answer:</i> In standard CNNs, information washes out in deep layers. DenseNet connects all layers directly via dense connectivity, maximizing gradient flow and encouraging extensive feature reuse, which is crucial for recognizing subtle radiographic lung consolidations.", body_style))

    story.append(Paragraph("<b>Q3: How does the system handle class imbalance during training?</b>", body_bold))
    story.append(Paragraph("<i>Answer:</i> The training pipeline calculates dynamic inverse class frequencies: <code>weights = total_samples / (n_classes * class_count)</code>. These weights are passed to <code>model.fit()</code>, ensuring gradient updates penalize minority-class misclassifications proportionally.", body_style))

    # Mandatory Legal / Clinical Disclaimer Box
    story.append(Spacer(1, 0.2 * cm))
    disc_text = (
        "<b>CLINICAL DISCLAIMER & REGULATORY NOTICE:</b> PneumoDetect AI is engineered exclusively as a research "
        "and clinical decision support framework. In accordance with medical device software guidelines, algorithmic outputs "
        "must undergo mandatory clinical correlation and confirmation by a certified radiologist or pulmonologist prior to "
        "prescribing or withholding medical intervention."
    )
    disc_box = Table([[Paragraph(disc_text, ParagraphStyle('Disc', fontName='Helvetica-Oblique', fontSize=8, textColor=colors.HexColor('#92400e'), leading=11, alignment=TA_JUSTIFY))]], colWidths=[17.4 * cm])
    disc_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), WARN_BG),
        ('BOX', (0, 0), (-1, -1), 1, WARN_BORDER),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(disc_box)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[OK] Document generated successfully at: {pdf_path}")
    return pdf_path

if __name__ == '__main__':
    build_pdf()


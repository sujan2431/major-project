/**
 * script.js — PneumoDetect AI | Multi-Class Front-End Logic
 *
 * Flow:
 *  1. User drag-drops or clicks to upload a chest X-ray image
 *  2. Patient Information Form appears (with thumbnail preview)
 *  3. User fills form fields (Name, ID, Age, Gender, Date)
 *  4. User clicks "Analyze X-Ray" → POST /predict
 *  5. Results displayed (diagnosis card, confidence bar, description)
 *  6. User clicks "Generate Patient Report" → POST /generate_report → PDF download
 *
 * Classes detected:
 *   Normal            → green  + lungs icon
 *   Bacterial Pneumonia → amber + bacteria icon
 *   Viral Pneumonia   → red   + virus icon
 *
 * Author : Final-Year Engineering Major Project
 */

document.addEventListener('DOMContentLoaded', () => {

    // =========================================================================
    //  DOM Element References
    // =========================================================================

    // Sections (mutually exclusive display)
    const uploadSection      = document.getElementById('upload-section');
    const patientFormSection = document.getElementById('patient-form-section');
    const loadingState       = document.getElementById('loading-state');
    const resultsSection     = document.getElementById('results-section');
    const errorMessage       = document.getElementById('error-message');

    // Upload zone
    const dropZone           = document.getElementById('drop-zone');
    const fileInput          = document.getElementById('file-input');

    // Patient form fields
    const imagePreview       = document.getElementById('image-preview');
    const removeBtn          = document.getElementById('remove-btn');
    const patientNameInput   = document.getElementById('patient-name');
    const patientIdInput     = document.getElementById('patient-id');
    const patientAgeInput    = document.getElementById('patient-age');
    const patientGenderInput = document.getElementById('patient-gender');
    const patientDateInput   = document.getElementById('patient-date');
    const analyzeBtn         = document.getElementById('analyze-btn');

    // Results elements
    const diagnosisCard      = document.getElementById('diagnosis-card');
    const diagnosisIcon      = document.getElementById('diagnosis-icon');
    const resultStatus       = document.getElementById('result-status');
    const resultTypeLabel    = document.getElementById('result-type-label');
    const confidenceValue    = document.getElementById('confidence-value');
    const progressFill       = document.getElementById('progress-fill');
    const descriptionText    = document.getElementById('description-text');
    const resultImage        = document.getElementById('result-image');
    const reportBtn          = document.getElementById('report-btn');
    const resetBtn           = document.getElementById('reset-btn');
    const reportStatus       = document.getElementById('report-status');
    const errorText          = document.getElementById('error-text');

    // Patient summary elements in results
    const psName             = document.getElementById('ps-name');
    const psId               = document.getElementById('ps-id');
    const psAge              = document.getElementById('ps-age');
    const psGender           = document.getElementById('ps-gender');
    const psDate             = document.getElementById('ps-date');

    // =========================================================================
    //  State
    // =========================================================================

    /** Currently selected File object */
    let currentFile = null;

    /**
     * Stores the last prediction response so we can include it in the report.
     * Shape: { result, confidence, description, image_url, image_path }
     */
    let lastPrediction = null;

    // =========================================================================
    //  Class Configuration — icons, colors, and labels per prediction class
    // =========================================================================

    /**
     * Per-class UI configuration.
     * Keys must exactly match the 'result' strings returned by the API.
     */
    const CLASS_CONFIG = {
        'Normal': {
            cardClass: 'success',
            iconHTML:  '<i class="fa-solid fa-lungs"></i>',
            label:     'No Pneumonia Detected',
        },
        'Bacterial Pneumonia': {
            cardClass: 'warning',
            iconHTML:  '<i class="fa-solid fa-bacterium"></i>',
            label:     'Bacterial Infection Detected',
        },
        'Viral Pneumonia': {
            cardClass: 'danger',
            iconHTML:  '<i class="fa-solid fa-virus"></i>',
            label:     'Viral Infection Detected',
        },
    };

    // =========================================================================
    //  Initialise date field with today's date
    // =========================================================================
    (function setDefaultDate() {
        const today = new Date();
        const yyyy  = today.getFullYear();
        const mm    = String(today.getMonth() + 1).padStart(2, '0');
        const dd    = String(today.getDate()).padStart(2, '0');
        if (patientDateInput) {
            patientDateInput.value = `${yyyy}-${mm}-${dd}`;
        }
    })();

    // =========================================================================
    //  Drag-and-Drop Event Handling
    // =========================================================================

    // Prevent browser defaults for all drag events on the drop zone
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, e => {
            e.preventDefault();
            e.stopPropagation();
        }, false);
    });

    // Add visual highlight when dragging over the zone
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('dragover');
        }, false);
    });

    // Remove visual highlight when drag leaves or file is dropped
    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('dragover');
        }, false);
    });

    // Handle dropped files
    dropZone.addEventListener('drop', e => {
        const files = e.dataTransfer.files;
        handleFiles(files);
    }, false);

    // Click on drop zone → open native file picker
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    // Handle file selected via native file picker
    fileInput.addEventListener('change', function () {
        handleFiles(this.files);
    });

    // =========================================================================
    //  File Handling — Validate + Preview → Show Patient Form
    // =========================================================================

    /**
     * Process the selected file: validate type, read as DataURL, show patient form.
     * @param {FileList} files - FileList from drag-drop or input change event
     */
    function handleFiles(files) {
        if (files.length === 0) return;

        const file = files[0];

        // Validate MIME type (accept image/*)
        if (!file.type.startsWith('image/')) {
            showError('Please upload an image file (JPG, PNG, or BMP).');
            return;
        }

        currentFile = file;
        lastPrediction = null;

        // Read file and populate the thumbnail inside the patient form
        const reader = new FileReader();
        reader.onload = e => {
            imagePreview.src = e.target.result;
            hideError();
            // Transition: upload section → patient form
            showSection('patient-form');
        };
        reader.readAsDataURL(file);
    }

    // =========================================================================
    //  Remove Image Button
    // =========================================================================

    removeBtn.addEventListener('click', () => {
        resetFileState();
        showSection('upload');
    });

    // =========================================================================
    //  Reset Button (in results → back to upload)
    // =========================================================================

    resetBtn.addEventListener('click', () => {
        resetFileState();
        lastPrediction = null;
        // Instantly reset progress bar (no transition)
        progressFill.style.transition = 'none';
        progressFill.style.width = '0%';
        setTimeout(() => {
            progressFill.style.transition = 'width 1.6s cubic-bezier(0.16, 1, 0.3, 1)';
        }, 50);
        showSection('upload');
    });

    // =========================================================================
    //  Section Manager
    // =========================================================================

    /**
     * Show one section, hide all others.
     * @param {'upload' | 'patient-form' | 'loading' | 'results'} name
     */
    function showSection(name) {
        uploadSection.classList.add('hidden');
        patientFormSection.classList.add('hidden');
        loadingState.classList.add('hidden');
        resultsSection.classList.add('hidden');

        if (name === 'upload')        uploadSection.classList.remove('hidden');
        if (name === 'patient-form')  patientFormSection.classList.remove('hidden');
        if (name === 'loading')       loadingState.classList.remove('hidden');
        if (name === 'results')       resultsSection.classList.remove('hidden');
    }

    // =========================================================================
    //  Analyze Button — POST /predict
    // =========================================================================

    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // Transition to loading
        showSection('loading');
        hideError();
        reportStatus.classList.add('hidden');

        // Build multipart form data
        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body:   formData,
            });

            const data = await response.json();

            // Small delay for UX — makes the loading animation feel meaningful
            setTimeout(() => {
                if (response.ok) {
                    lastPrediction = data;
                    showResults(data);
                    showSection('results');
                } else {
                    showError(data.error || 'An error occurred during prediction.');
                    showSection('patient-form');
                }
            }, 900);

        } catch (networkError) {
            loadingState.classList.add('hidden');
            showError('Network error. Please check if the server is running and try again.');
            showSection('patient-form');
        }
    });

    // =========================================================================
    //  Result Rendering
    // =========================================================================

    /**
     * Populate and display the results section with data from the API response.
     *
     * Expected data shape:
     * {
     *   result:      "Normal" | "Bacterial Pneumonia" | "Viral Pneumonia",
     *   confidence:  94.3,            // float, 0-100
     *   description: "...",           // medical description string
     *   image_url:   "/static/..."    // path to saved image on server
     *   image_path:  "static/..."     // server-side path for report
     * }
     *
     * @param {Object} data - Prediction response from POST /predict
     */
    function showResults(data) {
        const result      = data.result     || 'Unknown';
        const confidence  = parseFloat(data.confidence) || 0;
        const description = data.description || 'No description available.';
        const imageUrl    = data.image_url  || '';

        // ── Look up per-class UI configuration ──────────────────────────────
        const config = CLASS_CONFIG[result] || {
            cardClass: 'danger',
            iconHTML:  '<i class="fa-solid fa-question-circle"></i>',
            label:     'Unknown Result',
        };

        // ── Reset previous classes ───────────────────────────────────────────
        diagnosisCard.classList.remove('success', 'warning', 'danger');

        // ── Apply class-specific styling ─────────────────────────────────────
        diagnosisCard.classList.add(config.cardClass);
        diagnosisIcon.innerHTML     = config.iconHTML;
        resultStatus.textContent    = result;
        resultTypeLabel.textContent = config.label;

        // ── Populate medical description ─────────────────────────────────────
        descriptionText.textContent = description;

        // ── Populate confidence value ────────────────────────────────────────
        confidenceValue.textContent = confidence.toFixed(1) + '%';

        // ── Update the analysed X-ray image ─────────────────────────────────
        if (imageUrl) {
            resultImage.src = imageUrl;
            resultImage.alt = `Analysed X-Ray — ${result}`;
        }

        // ── Populate Patient Summary ─────────────────────────────────────────
        const name   = patientNameInput.value.trim()   || '—';
        const pid    = patientIdInput.value.trim()     || '—';
        const age    = patientAgeInput.value.trim()    || '—';
        const gender = patientGenderInput.value        || '—';
        const date   = formatDateDisplay(patientDateInput.value) || '—';

        psName.textContent   = name;
        psId.textContent     = pid;
        psAge.textContent    = age;
        psGender.textContent = gender;
        psDate.textContent   = date;

        // ── Animate confidence bar ───────────────────────────────────────────
        progressFill.style.transition = 'none';
        progressFill.style.width = '0%';

        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                progressFill.style.transition = 'width 1.6s cubic-bezier(0.16, 1, 0.3, 1)';
                progressFill.style.width = `${Math.min(confidence, 100)}%`;
            });
        });
    }

    /**
     * Format an ISO date string (YYYY-MM-DD) to a human-readable date.
     * @param {string} isoDate
     * @returns {string}
     */
    function formatDateDisplay(isoDate) {
        if (!isoDate) return '';
        try {
            const d = new Date(isoDate + 'T00:00:00');
            return d.toLocaleDateString('en-IN', {
                day: '2-digit', month: 'short', year: 'numeric'
            });
        } catch {
            return isoDate;
        }
    }

    // =========================================================================
    //  Generate Report Button — POST /generate_report → PDF download
    // =========================================================================

    reportBtn.addEventListener('click', async () => {
        if (!lastPrediction) {
            showError('No prediction data found. Please analyze an image first.');
            return;
        }

        // Show loading indicator
        reportBtn.disabled = true;
        reportStatus.classList.remove('hidden');
        hideError();

        // Collect patient info from form
        const payload = {
            patient_name: patientNameInput.value.trim()   || '—',
            patient_id:   patientIdInput.value.trim()     || '—',
            age:          patientAgeInput.value.trim()    || '—',
            gender:       patientGenderInput.value        || '—',
            date:         patientDateInput.value          || '',
            result:       lastPrediction.result,
            confidence:   lastPrediction.confidence,
            image_path:   lastPrediction.image_path       || '',
        };

        try {
            const response = await fetch('/generate_report', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (!response.ok) {
                const err = await response.json().catch(() => ({}));
                throw new Error(err.error || 'Report generation failed.');
            }

            // Download the PDF blob
            const blob     = await response.blob();
            const url      = URL.createObjectURL(blob);
            const safeName = (payload.patient_name || 'patient').replace(/\s+/g, '_');
            const filename = `PneumoDetect_Report_${safeName}.pdf`;

            const anchor   = document.createElement('a');
            anchor.href    = url;
            anchor.download = filename;
            document.body.appendChild(anchor);
            anchor.click();
            document.body.removeChild(anchor);
            URL.revokeObjectURL(url);

        } catch (err) {
            showError(`Report error: ${err.message}`);
        } finally {
            reportBtn.disabled = false;
            reportStatus.classList.add('hidden');
        }
    });

    // =========================================================================
    //  Error Handling Helpers
    // =========================================================================

    /**
     * Display an error message below the main panel.
     * @param {string} message - Human-readable error text
     */
    function showError(message) {
        errorMessage.classList.remove('hidden');
        errorText.textContent = message;
    }

    /** Hide the error message box */
    function hideError() {
        errorMessage.classList.add('hidden');
    }

    // =========================================================================
    //  Utilities
    // =========================================================================

    /** Clear internal file state and reset the native input */
    function resetFileState() {
        currentFile = null;
        fileInput.value = '';
        imagePreview.src = '';
    }

}); // end DOMContentLoaded

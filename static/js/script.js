document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadSection = document.getElementById('upload-section');
    const previewSection = document.getElementById('preview-section');
    const imagePreview = document.getElementById('image-preview');
    const removeBtn = document.getElementById('remove-btn');
    const analyzeBtn = document.getElementById('analyze-btn');
    const loadingState = document.getElementById('loading-state');
    const resultsSection = document.getElementById('results-section');
    const resultStatus = document.getElementById('result-status');
    const resultMessage = document.getElementById('result-message');
    const diagnosisCard = document.getElementById('diagnosis-card');
    const diagnosisIcon = document.getElementById('diagnosis-icon');
    const confidenceValue = document.getElementById('confidence-value');
    const progressFill = document.getElementById('progress-fill');
    const resetBtn = document.getElementById('reset-btn');
    const errorMessage = document.getElementById('error-message');
    const errorText = document.getElementById('error-text');

    let currentFile = null;

    // --- Drag and Drop Logic --- //

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }, false);

    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            const file = files[0];
            
            // Validate file type
            if (!file.type.match('image.*')) {
                showError("Please upload an image file (JPG, PNG).");
                return;
            }

            currentFile = file;
            const reader = new FileReader();

            reader.onload = function(e) {
                imagePreview.src = e.target.result;
                hideError();
                
                // Switch UI states
                uploadSection.classList.add('hidden');
                previewSection.classList.remove('hidden');
            }

            reader.readAsDataURL(file);
        }
    }

    // --- Button Actions --- //

    removeBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        previewSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
    });

    resetBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        resultsSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
        progressFill.style.width = '0%';
    });

    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // UI State -> Loading
        previewSection.classList.add('hidden');
        loadingState.classList.remove('hidden');
        hideError();

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            // Simulate slight delay for dramatic effect if it loads too fast
            setTimeout(() => {
                loadingState.classList.add('hidden');
                
                if (response.ok) {
                    showResults(data);
                } else {
                    showError(data.error || "An error occurred during prediction.");
                    previewSection.classList.remove('hidden');
                }
            }, 800);

        } catch (error) {
            loadingState.classList.add('hidden');
            showError("Network error or server is down. Please try again.");
            previewSection.classList.remove('hidden');
        }
    });

    // --- UI Helpers --- //

    function showResults(data) {
        resultsSection.classList.remove('hidden');
        
        // Reset classes
        diagnosisCard.classList.remove('danger', 'success');
        
        const confidence = parseFloat(data.confidence);
        const isPneumonia = data.result.toLowerCase().includes('pneumonia');
        
        if (isPneumonia) {
            diagnosisCard.classList.add('danger');
            diagnosisIcon.innerHTML = '<i class="fa-solid fa-virus"></i>';
            resultStatus.innerText = "Pneumonia Detected";
            resultMessage.innerText = "The AI model detected signs of pneumonia in the lungs.";
            confidenceValue.innerText = confidence.toFixed(1) + "%";
            confidenceValue.style.color = "var(--danger)";
        } else {
            diagnosisCard.classList.add('success');
            diagnosisIcon.innerHTML = '<i class="fa-solid fa-lungs"></i>';
            resultStatus.innerText = "Normal";
            resultMessage.innerText = "The lungs appear to be healthy. No signs of infection.";
            confidenceValue.innerText = confidence.toFixed(1) + "%";
            confidenceValue.style.color = "var(--success)";
        }

        // Animate the progress bar after a tiny delay for CSS transition
        setTimeout(() => {
            progressFill.style.width = `${confidence}%`;
        }, 100);
    }

    function showError(message) {
        errorMessage.classList.remove('hidden');
        errorText.innerText = message;
    }

    function hideError() {
        errorMessage.classList.add('hidden');
    }
});

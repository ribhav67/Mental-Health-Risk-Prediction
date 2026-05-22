// ============================================
// MENTAL HEALTH ANALYTICS DASHBOARD
// JavaScript Functionality
// ============================================

document.addEventListener('DOMContentLoaded', function() {
    const predictionForm = document.getElementById('predictionForm');
    const resultContainer = document.getElementById('resultContainer');

    if (predictionForm) {
        predictionForm.addEventListener('submit', handlePrediction);
    }
});

// Risk Assessment Result Descriptions
const riskDescriptions = {
    0: {
        level: 'Low Risk',
        class: 'low',
        description: 'Your mental health indicators suggest a low risk level. Keep maintaining your healthy lifestyle habits and continue with regular self-care practices.'
    },
    1: {
        level: 'Medium Risk',
        class: 'medium',
        description: 'You are at medium risk. Consider increasing physical activity, social interactions, and reducing screen time. Professional consultation is recommended.'
    },
    2: {
        level: 'High Risk',
        class: 'high',
        description: 'Your indicators show high risk. We strongly recommend consulting with a mental health professional for a comprehensive assessment and support plan.'
    }
};

// Handle Prediction Form Submission
async function handlePrediction(e) {
    e.preventDefault();

    // Get form values
    const age = parseFloat(document.getElementById('age').value);
    const gender = document.getElementById('gender').value;
    const occupation = document.getElementById('occupation').value;
    const screenTime = parseFloat(document.getElementById('screenTime').value);
    const exerciseFrequency = document.getElementById('exerciseFrequency').value;
    const socialInteractions = parseFloat(document.getElementById('socialInteractions').value);
    const meditation = parseFloat(document.getElementById('meditation').value);
    const caffeineIntake = document.getElementById('caffeineIntake').value;
    const bmiCategory = document.getElementById('bmiCategory').value;
    const hasChronicCondition = document.getElementById('chronic').checked ? 1 : 0;

    // Validate inputs
    if (!validateInputs(age, screenTime, socialInteractions, meditation)) {
        showError('Please enter valid values for all fields');
        return;
    }

    // Show loading state
    showLoadingState();

    try {
        // Make prediction request
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                Age: age,
                Gender: gender,
                Occupation: occupation,
                Daily_Screen_Time_Hours: screenTime,
                Exercise_Frequency: exerciseFrequency,
                Social_Interactions_Per_Week: socialInteractions,
                Meditation_Practice: meditation,
                Caffeine_Intake_Daily: caffeineIntake,
                BMI_Category: bmiCategory,
                Has_Chronic_Condition: hasChronicCondition
            })
        });

        if (!response.ok) {
            throw new Error('Prediction request failed');
        }

        const data = await response.json();
        displayResult(data.risk_level);

    } catch (error) {
        console.error('Error:', error);
        showError('An error occurred while getting the prediction. Please try again.');
    }
}

// Validate Input Values
function validateInputs(age, screenTime, socialInteractions, meditation) {
    // Age should be between 1 and 120
    if (age < 1 || age > 120) return false;
    // Screen time should be between 0 and 24
    if (screenTime < 0 || screenTime > 24) return false;
    // Social interactions should be non-negative
    if (socialInteractions < 0) return false;
    // Meditation should be non-negative
    if (meditation < 0 || meditation > 1440) return false;

    return true;
}

// Display Prediction Result
function displayResult(riskLevel) {
    const resultContainer = document.getElementById('resultContainer');
    const resultBox = document.getElementById('resultBox');
    const resultLevelDiv = document.getElementById('resultLevel');
    const resultDescription = document.getElementById('resultDescription');

    const riskInfo = riskDescriptions[riskLevel];

    if (!riskInfo) {
        showError('Invalid risk level returned');
        return;
    }

    // Update result display
    resultLevelDiv.textContent = riskInfo.level;
    resultLevelDiv.className = `result-level ${riskInfo.class}`;
    resultDescription.textContent = riskInfo.description;

    // Show result container with animation
    resultContainer.style.display = 'block';
    resultBox.style.animation = 'none';
    setTimeout(() => {
        resultBox.style.animation = 'slideIn 0.4s ease-out';
    }, 10);

    // Scroll to result
    setTimeout(() => {
        resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 100);
}

// Show Loading State
function showLoadingState() {
    const btn = document.querySelector('.btn-predict');
    const originalText = btn.textContent;

    btn.disabled = true;
    btn.textContent = 'Analyzing...';
    btn.style.opacity = '0.7';

    // Restore button after 2 seconds max (in case something goes wrong)
    setTimeout(() => {
        if (btn.disabled) {
            btn.disabled = false;
            btn.textContent = originalText;
            btn.style.opacity = '1';
        }
    }, 5000);
}

// Restore Button State
function restoreButton() {
    const btn = document.querySelector('.btn-predict');
    btn.disabled = false;
    btn.textContent = 'Get Risk Assessment';
    btn.style.opacity = '1';
}

// Show Error Message
function showError(message) {
    restoreButton();
    
    // Create error alert
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-alert';
    errorDiv.textContent = message;
    errorDiv.style.cssText = `
        background: rgba(245, 101, 101, 0.1);
        border: 2px solid #f56565;
        color: #f56565;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        animation: slideIn 0.3s ease-out;
    `;

    const form = document.getElementById('predictionForm');
    const existingError = form.querySelector('.error-alert');
    
    if (existingError) {
        existingError.remove();
    }

    form.appendChild(errorDiv);

    // Remove error after 5 seconds
    setTimeout(() => {
        if (errorDiv.parentNode) {
            errorDiv.remove();
        }
    }, 5000);
}

// Smooth scroll on page load
function smoothScroll() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });
}

// Initialize smooth scroll on load
smoothScroll();

// Add animation on scroll
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
};

const observer = new IntersectionObserver(function(entries) {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.style.opacity = '1';
            entry.target.style.transform = 'translateY(0)';
        }
    });
}, observerOptions);

// Observe stat cards and graph cards
document.querySelectorAll('.stat-card, .graph-card, .dataset-container').forEach(el => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(20px)';
    el.style.transition = 'all 0.6s ease-out';
    observer.observe(el);
});

// Form input effects
document.querySelectorAll('input').forEach(input => {
    input.addEventListener('focus', function() {
        this.parentElement.style.transform = 'scale(1.01)';
    });

    input.addEventListener('blur', function() {
        this.parentElement.style.transform = 'scale(1)';
    });
});

// Prevent non-numeric input in number fields
document.querySelectorAll('input[type="number"]').forEach(input => {
    input.addEventListener('keypress', function(e) {
        if (!/[\d.]/.test(e.key) && e.key !== 'Backspace') {
            e.preventDefault();
        }
    });
});

// Log when page loads successfully
console.log('%c🧠 Mental Health Analytics Dashboard Loaded', 'color: #667eea; font-size: 16px; font-weight: bold');
console.log('%cVersion 1.0', 'color: #764ba2; font-size: 12px');

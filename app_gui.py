from flask import Flask, request, jsonify, render_template_string
import pickle
import os
import sys
from pathlib import Path
import numpy as np
import json
import webbrowser
import threading
import time
import logging
import re
from urllib.parse import urlparse
import requests
from datetime import datetime
from urllib3.exceptions import InsecureRequestWarning
import warnings
warnings.simplefilter('ignore', InsecureRequestWarning)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Path setup
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / 'models'
DATA_DIR = PROJECT_DIR / 'data'
MODEL_PATH = MODELS_DIR / 'phishing_model.bin'

app = Flask(__name__)

# Load model on startup
def load_model():
    """Load the trained model or train a new one if not available"""
    if MODEL_PATH.exists():
        logger.info(f"Loading existing model from {MODEL_PATH}")
        with open(MODEL_PATH, 'rb') as f_in:
            return pickle.load(f_in)
    else:
        logger.info("No existing model found. Training a new model...")
        # Import training module and train a new model
        sys.path.insert(0, str(PROJECT_DIR / 'src'))
        from train import train_and_save_model
        train_and_save_model()
        with open(MODEL_PATH, 'rb') as f_in:
            return pickle.load(f_in)

try:
    dv, model = load_model()
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    dv, model = None, None

# Feature descriptions and default values
FEATURES = [
    {"name": "having_ip_address", "description": "URL contains IP address instead of domain", "values": [-1, 1], "default": 1},
    {"name": "url_length", "description": "Length of the URL", "values": [-1, 0, 1], "default": 1},
    {"name": "shortining_service", "description": "URL uses a shortening service", "values": [-1, 1], "default": 1},
    {"name": "having_at_symbol", "description": "URL contains @ symbol", "values": [-1, 1], "default": 1},
    {"name": "double_slash_redirecting", "description": "URL contains // in unusual place", "values": [-1, 1], "default": 1},
    {"name": "prefix_suffix", "description": "Domain has prefix/suffix with hyphen", "values": [-1, 1], "default": 1},
    {"name": "having_sub_domain", "description": "Number of subdomains", "values": [-1, 0, 1], "default": 1},
    {"name": "sslfinal_state", "description": "SSL certificate validity", "values": [-1, 0, 1], "default": 1},
    {"name": "domain_registeration_length", "description": "Domain registration duration", "values": [-1, 1], "default": 1},
    {"name": "favicon", "description": "Favicon loaded from external domain", "values": [-1, 1], "default": 1},
    {"name": "port", "description": "Uses non-standard ports", "values": [-1, 1], "default": 1},
    {"name": "https_token", "description": "HTTPS in domain name", "values": [-1, 1], "default": 1},
    {"name": "request_url", "description": "External resources loaded", "values": [-1, 1], "default": 1},
    {"name": "url_of_anchor", "description": "Links point to external domains", "values": [-1, 0, 1], "default": 1},
    {"name": "links_in_tags", "description": "External links in tags", "values": [-1, 0, 1], "default": 1},
    {"name": "sfh", "description": "Form actions to external site", "values": [-1, 0, 1], "default": 1},
    {"name": "submitting_to_email", "description": "Form submits to email", "values": [-1, 1], "default": 1},
    {"name": "abnormal_url", "description": "URL doesn't match domain", "values": [-1, 0, 1], "default": 1},
    {"name": "redirect", "description": "Number of redirects", "values": [-1, 0, 1], "default": 1},
    {"name": "on_mouseover", "description": "Status bar customization", "values": [-1, 1], "default": 1},
    {"name": "rightclick", "description": "Right-click disabled", "values": [-1, 1], "default": 1},
    {"name": "popupwidnow", "description": "Pop-up windows used", "values": [-1, 1], "default": 1},
    {"name": "iframe", "description": "Uses iframes", "values": [-1, 1], "default": 1},
    {"name": "age_of_domain", "description": "Domain age", "values": [-1, 1], "default": 1},
    {"name": "dnsrecord", "description": "DNS record exists", "values": [-1, 1], "default": 1},
    {"name": "web_traffic", "description": "Website traffic (Alexa rank)", "values": [-1, 0, 1], "default": 1},
    {"name": "page_rank", "description": "Google PageRank", "values": [-1, 1], "default": 1},
    {"name": "google_index", "description": "Indexed by Google", "values": [-1, 1], "default": 1},
    {"name": "links_pointing_to_page", "description": "External links to site", "values": [-1, 1], "default": 1},
    {"name": "statistical_report", "description": "In phishing databases", "values": [-1, 1], "default": 1}
]

# Create a dictionary for example values
EXAMPLES = {
    "legitimate": {
        "having_ip_address": 1,  # No IP address in URL (good)
        "url_length": 1,         # Normal URL length (good)
        "shortining_service": 1,  # No URL shortening service (good)
        "having_at_symbol": 1,    # No @ symbol in URL (good)
        "double_slash_redirecting": 1,  # No redirecting with // (good)
        "prefix_suffix": 1,       # No prefix/suffix with hyphen (good)
        "having_sub_domain": 1,   # Normal number of subdomains (good)
        "sslfinal_state": 1,      # Valid SSL certificate (good)
        "domain_registeration_length": 1,  # Long registration (good)
        "favicon": 1,             # Favicon from same domain (good)
        "port": 1,                # Standard ports used (good)
        "https_token": 1,         # HTTPS not in domain name (good)
        "request_url": 1,         # Resources from same domain (good)
        "url_of_anchor": 1,       # Links to same domain (good)
        "links_in_tags": 1,       # Links in tags to same domain (good)
        "sfh": 1,                 # Form actions to same domain (good)
        "submitting_to_email": 1, # No form submissions to email (good)
        "abnormal_url": 1,        # URL matches domain (good)
        "redirect": 0,            # No redirects (good)
        "on_mouseover": 1,        # No status bar customization (good)
        "rightclick": 1,          # Right-click not disabled (good)
        "popupwidnow": 1,         # No pop-up windows (good)
        "iframe": 1,              # No iframes (good)
        "age_of_domain": 1,       # Domain is old (good)
        "dnsrecord": 1,           # DNS record exists (good)
        "web_traffic": 1,         # High web traffic (good)
        "page_rank": 1,           # High page rank (good)
        "google_index": 1,        # Indexed by Google (good)
        "links_pointing_to_page": 1,  # Many links to page (good)
        "statistical_report": 1   # Not in phishing databases (good)
    },
    "phishing": {
        "having_ip_address": -1,  # IP address in URL (bad)
        "url_length": -1,         # Very long URL (bad)
        "shortining_service": -1, # Uses URL shortening service (bad)
        "having_at_symbol": -1,   # Contains @ symbol in URL (bad)
        "double_slash_redirecting": -1,  # Redirecting with // (bad)
        "prefix_suffix": -1,      # Has prefix/suffix with hyphen (bad)
        "having_sub_domain": -1,  # Many subdomains (bad)
        "sslfinal_state": -1,     # Invalid SSL certificate (bad)
        "domain_registeration_length": -1,  # Short registration (bad)
        "favicon": -1,            # Favicon from external domain (bad)
        "port": -1,               # Non-standard ports used (bad)
        "https_token": -1,        # HTTPS in domain name (bad)
        "request_url": -1,        # Resources from external domains (bad)
        "url_of_anchor": -1,      # Links to external domains (bad)
        "links_in_tags": -1,      # Links in tags to external domains (bad)
        "sfh": -1,                # Form actions to external domains (bad)
        "submitting_to_email": -1, # Forms submit to email (bad)
        "abnormal_url": -1,       # URL doesn't match domain (bad)
        "redirect": 1,            # Multiple redirects (bad)
        "on_mouseover": -1,       # Status bar customized (bad)
        "rightclick": -1,         # Right-click disabled (bad)
        "popupwidnow": -1,        # Uses pop-up windows (bad)
        "iframe": -1,             # Uses iframes (bad)
        "age_of_domain": -1,      # Domain is new (bad)
        "dnsrecord": -1,          # No DNS record (bad)
        "web_traffic": -1,        # Low web traffic (bad)
        "page_rank": -1,          # Low page rank (bad)
        "google_index": -1,       # Not indexed by Google (bad)
        "links_pointing_to_page": -1, # Few links to page (bad)
        "statistical_report": -1  # In phishing databases (bad)
    },
    "mixed": {
        "having_ip_address": 1,
        "url_length": 0,
        "shortining_service": 1,
        "having_at_symbol": -1,
        "double_slash_redirecting": -1,
        "prefix_suffix": 1,
        "having_sub_domain": -1,
        "sslfinal_state": 0,
        "domain_registeration_length": -1,
        "favicon": -1,
        "port": 1,
        "https_token": -1,
        "request_url": 0,
        "url_of_anchor": 0,
        "links_in_tags": 1,
        "sfh": -1,
        "submitting_to_email": -1,
        "abnormal_url": -1,
        "redirect": 1,
        "on_mouseover": -1,
        "rightclick": -1,
        "popupwidnow": -1,
        "iframe": -1,
        "age_of_domain": 0,
        "dnsrecord": 1,
        "web_traffic": 0,
        "page_rank": 1,
        "google_index": -1,
        "links_pointing_to_page": -1,
        "statistical_report": -1
    }
}

# HTML template for the GUI
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Phishing Website Detector</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body {
            font-family: 'Inter', sans-serif;
        }
        .tabcontent {
            display: none;
        }
        .tabcontent.active {
            display: block;
        }
        /* Simple table styling */
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }
        th, td {
            text-align: left;
            padding: 0.75rem;
            border-bottom: 1px solid #e5e7eb; /* gray-200 */
        }
        th {
            background-color: #f9fafb; /* gray-50 */
        }
        tbody tr:nth-child(odd) {
            background-color: #f9fafb; /* gray-50 */
        }
        details > summary {
            cursor: pointer;
            font-weight: 500;
        }
        .loader {
            border: 4px solid #f3f3f3; /* light grey */
            border-top: 4px solid #3b82f6; /* blue-500 */
            border-radius: 50%;
            width: 24px;
            height: 24px;
            animation: spin 1s linear infinite;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body class="bg-slate-50 text-slate-800">
    <div class="max-w-7xl mx-auto p-4 sm:p-6 lg:p-8">
        <!-- Header -->
        <div class="text-center mb-8">
            <h1 class="text-4xl font-bold text-slate-900">Phishing Website Detector</h1>
            <p class="mt-2 text-lg text-slate-600">Analyze website features to detect phishing attempts using AI.</p>
        </div>
        
        <!-- Tab Navigation -->
        <div class="mb-6">
            <div class="border-b border-slate-200">
                <nav class="-mb-px flex space-x-6" id="tab-nav">
                    <button class="tablinks active shrink-0 border-b-2 border-sky-500 px-1 pb-4 text-sm font-medium text-sky-600" onclick="openTab(event, 'predictionTab')">
                        Prediction
                    </button>
                    <button class="tablinks shrink-0 border-b-2 border-transparent px-1 pb-4 text-sm font-medium text-slate-500 hover:border-slate-300 hover:text-slate-700" onclick="openTab(event, 'modelTab')">
                        Model Management
                    </button>
                    <button class="tablinks shrink-0 border-b-2 border-transparent px-1 pb-4 text-sm font-medium text-slate-500 hover:border-slate-300 hover:text-slate-700" onclick="openTab(event, 'helpTab')">
                        Help
                    </button>
                </nav>
            </div>
        </div>
        
        <!-- Prediction Tab -->
        <div id="predictionTab" class="tabcontent active">
            <div class="grid grid-cols-1 lg:grid-cols-3 gap-8">
                <!-- Left Panel: Features -->
                <div class="lg:col-span-2 bg-white p-6 rounded-xl shadow-sm border border-slate-200">
                    <div class="flex flex-wrap items-center justify-between gap-4 mb-6">
                         <h2 class="text-2xl font-semibold text-slate-900">Website Features</h2>
                         <div class="flex items-center space-x-2">
                            <button onclick="predictPhishing()" id="predictBtn" class="bg-sky-600 text-white font-semibold py-2 px-5 rounded-lg hover:bg-sky-700 focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 transition-colors duration-200">Predict</button>
                            <div id="loader" class="loader hidden"></div>
                        </div>
                    </div>

                    <div class="flex flex-wrap gap-4 mb-6 pb-6 border-b border-slate-200">
                         <button onclick="loadExample('legitimate')" class="bg-slate-200 text-slate-700 font-medium py-2 px-4 rounded-lg hover:bg-slate-300 transition-colors">Load Legitimate Example</button>
                         <button onclick="loadExample('phishing')" class="bg-slate-200 text-slate-700 font-medium py-2 px-4 rounded-lg hover:bg-slate-300 transition-colors">Load Phishing Example</button>
                         <button onclick="loadExample('mixed')" class="bg-slate-200 text-slate-700 font-medium py-2 px-4 rounded-lg hover:bg-slate-300 transition-colors">Load Mixed Example</button>
                         <button onclick="resetFeatures()" class="text-slate-600 hover:text-sky-600 font-medium py-2 px-4 rounded-lg">Reset All</button>
                    </div>

                    <div class="space-y-1 mb-6">
                        <p class="text-sm text-slate-600">Current selection: <span class="font-semibold text-slate-800" id="analyzedInfo">Custom feature set</span></p>
                        <p class="text-sm text-slate-500" id="status">Adjust the features below or load an example.</p>
                    </div>

                    <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6" id="featureGrid">
                        <!-- Features will be populated here -->
                    </div>
                </div>
                
                <!-- Right Panel: Results & URL Analysis -->
                <div class="lg:col-span-1 space-y-8">
                     <div class="bg-white p-6 rounded-xl shadow-sm border border-slate-200">
                         <h2 class="text-2xl font-semibold text-slate-900 mb-4">Results</h2>
                         <div id="resultPanel" class="text-slate-600">
                             <p>Click "Predict" to analyze the manually set features.</p>
                         </div>
                     </div>

                     <div class="bg-white p-6 rounded-xl shadow-sm border border-slate-200">
                         <h2 class="text-2xl font-semibold text-slate-900 mb-4">Analyze URL Directly</h2>
                         <div class="flex flex-col space-y-4">
                             <input type="text" id="urlInput" placeholder="e.g., example.com" class="w-full px-4 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-sky-500">
                             <div class="flex items-center space-x-3">
                                <button onclick="analyzeUrl()" class="bg-slate-700 text-white font-semibold py-2 px-5 rounded-lg hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-500 focus:ring-offset-2 transition-colors duration-200">Analyze URL</button>
                                <div id="urlLoader" class="loader hidden"></div>
                             </div>
                         </div>
                         <div id="urlResults" class="mt-4 text-slate-600">
                             <p>Enter a URL for an automated analysis.</p>
                         </div>
                     </div>
                </div>
            </div>
        </div>
        
        <!-- Model Management Tab -->
        <div id="modelTab" class="tabcontent bg-white p-6 rounded-xl shadow-sm border border-slate-200">
            <h2 class="text-2xl font-semibold text-slate-900 mb-4">Model Management</h2>
            <div class="space-y-2 text-slate-600 mb-6">
                <p><strong>Model path:</strong> <span id="modelPath" class="font-mono bg-slate-100 px-2 py-1 rounded">{{ model_path }}</span></p>
                <p><strong>Model status:</strong> <span id="modelStatus" class="font-medium">{{ 'Loaded' if model_exists else 'Not found' }}</span></p>
                <p><strong>Last trained:</strong> <span id="lastTrained">{{ last_trained }}</span></p>
            </div>
            <div class="flex flex-wrap gap-4 mb-6">
                <button onclick="trainModel()" class="bg-sky-600 text-white font-semibold py-2 px-5 rounded-lg hover:bg-sky-700">Train New Model</button>
                <button onclick="cleanupTemp()" class="bg-slate-200 text-slate-700 font-medium py-2 px-4 rounded-lg hover:bg-slate-300">Clean Temporary Files</button>
                <button onclick="cleanupAll()" class="text-red-600 hover:text-red-800 font-medium py-2 px-4 rounded-lg">Clean All (including model)</button>
            </div>
            <div id="modelResults" class="bg-slate-50 p-4 rounded-lg text-slate-700">
                <p>Use the controls above to manage your model.</p>
            </div>
        </div>
        
        <!-- Help Tab -->
        <div id="helpTab" class="tabcontent bg-white p-6 rounded-xl shadow-sm border border-slate-200">
             <h2 class="text-2xl font-semibold text-slate-900 mb-6">Help & Documentation</h2>
             <div class="space-y-6 text-slate-600">
                <div>
                    <h3 class="text-xl font-semibold text-slate-800 mb-2">Understanding the Features</h3>
                     <p>Each feature represents a characteristic of a website. Values are encoded as follows:</p>
                    <ul class="list-disc list-inside mt-2 space-y-1">
                        <li><span class="font-bold text-green-600">1:</span> A characteristic typically found in legitimate websites.</li>
                        <li><span class="font-bold text-amber-600">0:</span> A neutral or ambiguous characteristic.</li>
                        <li><span class="font-bold text-red-600">-1:</span> A characteristic commonly found in phishing websites.</li>
                    </ul>
                </div>
                <div>
                     <h3 class="text-xl font-semibold text-slate-800 mb-2">How to Use</h3>
                     <ol class="list-decimal list-inside space-y-1">
                        <li>Manually set feature values based on your own analysis.</li>
                        <li>Alternatively, enter a URL for an automated analysis.</li>
                        <li>Click "Predict" or "Analyze URL" to get the result.</li>
                    </ol>
                </div>
                 <div>
                    <h3 class="text-xl font-semibold text-slate-800 mb-2">Feature Descriptions</h3>
                    <div class="space-y-2">
                        {% for feature in features %}
                        <p><strong>{{ feature.name }}:</strong> {{ feature.description }}</p>
                        {% endfor %}
                    </div>
                </div>
             </div>
        </div>
    </div>

    <script>
        // --- DATA FROM SERVER (placeholders) ---
        const features = {{ features|tojson|default('[]') }};
        const examples = {{ examples|tojson|default('{}') }};

        // --- CORE LOGIC ---
        function initializeFeatures() {
            const grid = document.getElementById('featureGrid');
            if (!grid) return;
            grid.innerHTML = '';
            
            features.forEach(feature => {
                const div = document.createElement('div');
                div.className = 'flex flex-col space-y-2';
                
                const label = document.createElement('label');
                label.textContent = feature.name;
                label.htmlFor = feature.name;
                label.className = 'font-medium text-slate-700';

                const description = document.createElement('p');
                description.textContent = feature.description;
                description.className = 'text-xs text-slate-500';
                
                const select = document.createElement('select');
                select.id = feature.name;
                select.name = feature.name;
                select.className = 'w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-sky-500';
                
                feature.values.forEach(value => {
                    const option = document.createElement('option');
                    option.value = value;
                    option.textContent = value;
                    if (value === feature.default) {
                        option.selected = true;
                    }
                    select.appendChild(option);
                });
                
                div.appendChild(label);
                div.appendChild(description);
                div.appendChild(select);
                
                grid.appendChild(div);
            });
        }
        
        function loadExample(exampleName) {
            const exampleData = examples[exampleName];
            if (!exampleData) return;
            
            document.getElementById('analyzedInfo').textContent = `${exampleName.charAt(0).toUpperCase() + exampleName.slice(1)} Example`;
            features.forEach(feature => {
                const select = document.getElementById(feature.name);
                if (select && exampleData[feature.name] !== undefined) {
                    select.value = exampleData[feature.name];
                }
            });
            
            document.getElementById('status').textContent = `Loaded ${exampleName} example features.`;
        }
        
        function resetFeatures() {
            features.forEach(feature => {
                const select = document.getElementById(feature.name);
                if (select) {
                    select.value = feature.default;
                }
            });
            document.getElementById('analyzedInfo').textContent = 'Custom feature set';
            document.getElementById('status').textContent = 'All features have been reset to their defaults.';
        }
        
        function getFeatureValues() {
            const values = {};
            features.forEach(feature => {
                const select = document.getElementById(feature.name);
                if (select) {
                    values[feature.name] = parseInt(select.value, 10);
                }
            });
            return values;
        }

        function displayResults(panel, data, featureValues) {
            let resultHTML = '';
            if (data.error) {
                resultHTML = `<p class="text-red-600 font-semibold">Error: ${data.error}</p>`;
            } else {
                const probability = (data.legitimacy_probability * 100).toFixed(2);
                const isPhishing = data.is_phishing;
                
                const resultClass = isPhishing ? 'bg-red-100 text-red-800' : 'bg-green-100 text-green-800';
                const verdict = isPhishing ? 'PHISHING DETECTED' : 'LEGITIMATE WEBSITE';
                
                const featureRows = Object.keys(data.features || featureValues || {})
                    .map(k => {
                        const val = data.features ? data.features[k] : featureValues[k];
                        let reason = (data.explanations && data.explanations[k]) ? data.explanations[k] : 'N/A';
                        reason = reason.replaceAll('<','&lt;').replaceAll('>','&gt;');
                        return `<tr><td>${k}</td><td class="font-mono text-center">${val}</td><td>${reason}</td></tr>`;
                    })
                    .join('');

                resultHTML = `
                    <div class="p-4 rounded-lg text-center font-bold text-lg ${resultClass}">${verdict}</div>
                    <div class="mt-4 space-y-1 text-sm">
                        <p><strong>Legitimacy Probability:</strong> ${probability}%</p>
                        <p class="text-slate-500">Threshold: 50% (lower is more likely phishing)</p>
                    </div>
                    ${data.url ? `<p class="text-sm mt-2"><strong>URL Analyzed:</strong> ${data.url}</p>` : ''}
                    <details class="mt-4 text-sm">
                        <summary>Show Prediction Breakdown</summary>
                        <table>
                            <thead><tr><th>Feature</th><th>Value</th><th>Reason</th></tr></thead>
                            <tbody>${featureRows}</tbody>
                        </table>
                        <p class="text-xs text-slate-500 mt-2">Value Legend: 1 (Legitimate), 0 (Suspicious), -1 (Phishing)</p>
                    </details>
                `;
            }
            panel.innerHTML = resultHTML;
        }

        function predictPhishing() {
            const featureValues = getFeatureValues();
            const status = document.getElementById('status');
            const loader = document.getElementById('loader');
            const resultPanel = document.getElementById('resultPanel');
            
            document.getElementById('analyzedInfo').textContent = 'Custom Feature Set';
            status.textContent = 'Predicting...';
            loader.classList.remove('hidden');
            
            fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(featureValues),
            })
            .then(response => response.json())
            .then(data => {
                status.textContent = 'Prediction complete.';
                displayResults(resultPanel, data, featureValues);
            })
            .catch(error => {
                status.textContent = 'Error during prediction.';
                resultPanel.innerHTML = `<p class="text-red-600"><strong>Error:</strong> ${error.message}. Please ensure the server is running.</p>`;
            })
            .finally(() => {
                loader.classList.add('hidden');
            });
        }
        
        function analyzeUrl() {
            const urlInput = document.getElementById('urlInput').value.trim();
            const urlLoader = document.getElementById('urlLoader');
            const urlResults = document.getElementById('urlResults');
            
            if (!urlInput) {
                urlResults.innerHTML = `<p class="text-amber-700">Please enter a URL to analyze.</p>`;
                return;
            }
            
            urlLoader.classList.remove('hidden');
            urlResults.innerHTML = `<p>Analyzing: ${urlInput}...</p>`;
            
            fetch('/analyze-url', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url: urlInput }),
            })
            .then(response => response.json())
            .then(data => {
                displayResults(urlResults, data);
                if (data.features) {
                     document.getElementById('analyzedInfo').textContent = `Features from ${data.url}`;
                     Object.keys(data.features).forEach(key => {
                        const select = document.getElementById(key);
                        if (select) select.value = data.features[key];
                    });
                }
            })
            .catch(error => {
                urlResults.innerHTML = `<p class="text-red-600"><strong>Error:</strong> ${error.message}. Please ensure the server is running.</p>`;
            })
            .finally(() => {
                 urlLoader.classList.add('hidden');
            });
        }
        
        // --- MODEL MANAGEMENT & TABS ---
        function trainModel() {
            const modelResults = document.getElementById('modelResults');
            modelResults.innerHTML = '<p>Training in progress... This may take a moment.</p>';
            fetch('/train', { method: 'POST' })
            .then(r => r.json())
            .then(data => {
                modelResults.innerHTML = data.success 
                    ? `<p class="text-green-700">Model trained successfully!</p><p>${data.message}</p>`
                    : `<p class="text-red-700">Error: ${data.error}</p>`;
                if(data.success) {
                    document.getElementById('modelStatus').textContent = 'Loaded';
                    document.getElementById('lastTrained').textContent = data.timestamp;
                }
            }).catch(e => modelResults.innerHTML = `<p class="text-red-700">Error: ${e.message}</p>`);
        }

        function cleanup(cleanAll) {
             fetch('/cleanup', { 
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ clean_all: cleanAll })
            })
            .then(r => r.json())
            .then(data => {
                document.getElementById('modelResults').innerHTML = `<p>${data.message}</p><p>Items removed: ${data.cleaned_count}</p>`;
                if (cleanAll) document.getElementById('modelStatus').textContent = 'Deleted';
            }).catch(e => document.getElementById('modelResults').innerHTML = `<p class="text-red-700">Error: ${e.message}</p>`);
        }

        function cleanupTemp() { cleanup(false); }
        function cleanupAll() {
            if (confirm("This will delete the trained model. Are you sure?")) {
                cleanup(true);
            }
        }
        
        function openTab(evt, tabName) {
            document.querySelectorAll('.tabcontent').forEach(tc => tc.classList.remove('active'));
            document.querySelectorAll('.tablinks').forEach(tl => {
                tl.classList.remove('active', 'border-sky-500', 'text-sky-600');
                tl.classList.add('border-transparent', 'text-slate-500', 'hover:border-slate-300', 'hover:text-slate-700');
            });
            document.getElementById(tabName).classList.add('active');
            evt.currentTarget.classList.add('active', 'border-sky-500', 'text-sky-600');
            evt.currentTarget.classList.remove('border-transparent', 'text-slate-500', 'hover:border-slate-300', 'hover:text-slate-700');
        }
        
        window.onload = function() {
            initializeFeatures();
        };
    </script>
</body>
</html>


'''

@app.route('/')
def index():
    model_exists = MODEL_PATH.exists()
    last_trained = "Unknown"
    if model_exists:
        try:
            last_trained = time.ctime(os.path.getmtime(MODEL_PATH))
        except:
            pass
            
    return render_template_string(
        HTML_TEMPLATE, 
        features=FEATURES, 
        examples=EXAMPLES,
        model_path=str(MODEL_PATH),
        model_exists=model_exists,
        last_trained=last_trained
    )

@app.route('/predict', methods=['POST'])
def predict():
    if dv is None or model is None:
        return jsonify({"error": "Model not loaded. Please train the model first."})
    
    try:
        website = request.get_json()
        if not website:
            return jsonify({"error": "No data provided"})
        
        # Prepare features preserving numeric values that the DictVectorizer expects.
        # If the vectorizer learned one-hot encoded categorical levels (feature=value pattern),
        # we must pass the value as a string; otherwise, keep it numeric.
        website_prepared = {}
        feature_names = getattr(dv, "feature_names_", [])
        for key, value in website.items():
            # Detect if this key was treated as categorical during training.
            is_categorical = any(fn.startswith(f"{key}=") for fn in feature_names)
            website_prepared[key] = str(value) if is_categorical else value
        
        # Transform the features for prediction
        X = dv.transform([website_prepared])
        
        # Make prediction using original project logic
        y_pred = model.predict_proba(X)[0, 1]
        is_phishing = y_pred < 0.5

        # Build simple explanation for each manual feature
        explanations = {k: "selected manually" for k in website_prepared}
        
        return jsonify({
            "legitimacy_probability": float(y_pred),
            "is_phishing": bool(is_phishing),
            "features": website_prepared,
            "explanations": explanations
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)})

@app.route('/train', methods=['POST'])
def train():
    try:
        start_time = time.time()
        
        # Import the training module
        sys.path.insert(0, str(PROJECT_DIR / 'src'))
        try:
            from train import train_and_save_model
        except ImportError as e:
            logger.error("Training module not found: %s", e)
            return jsonify({"error": "Training module missing. Please ensure src/train.py exists."})
        
        # Train the model
        model_path = train_and_save_model()
        
        # Reload the model
        global dv, model
        with open(MODEL_PATH, 'rb') as f_in:
            dv, model = pickle.load(f_in)
        
        training_time = time.time() - start_time
        
        return jsonify({
            "success": True,
            "message": f"Model saved to {model_path}",
            "training_time": round(training_time, 2),
            "timestamp": time.ctime()
        })
        
    except Exception as e:
        logger.error(f"Training error: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        })

@app.route('/cleanup', methods=['POST'])
def cleanup():
    try:
        data = request.get_json()
        clean_all = data.get('clean_all', False)
        
        cleaned_count = 0
        
        # Cleanup patterns
        cleanup_patterns = [
            "**/__pycache__",
            "**/*.pyc",
            "**/*.pyo",
            "**/*.pyd",
            "**/.pytest_cache",
            "**/.coverage",
        ]
        
        # Process each pattern
        for pattern in cleanup_patterns:
            for item in PROJECT_DIR.glob(pattern):
                if item.is_file():
                    logger.info(f"Removing file: {item.relative_to(PROJECT_DIR)}")
                    item.unlink()
                    cleaned_count += 1
                elif item.is_dir():
                    logger.info(f"Removing directory: {item.relative_to(PROJECT_DIR)}")
                    import shutil
                    shutil.rmtree(item)
                    cleaned_count += 1
        
        # Clean model if requested
        if clean_all and MODEL_PATH.exists():
            logger.info(f"Removing model file: {MODEL_PATH.relative_to(PROJECT_DIR)}")
            MODEL_PATH.unlink()
            cleaned_count += 1
            
            # Reset model variables
            global dv, model
            dv, model = None, None
        
        message = "Cleanup completed successfully."
        if clean_all:
            message += " Model has been removed."
        
        return jsonify({
            "success": True,
            "message": message,
            "cleaned_count": cleaned_count
        })
        
    except Exception as e:
        logger.error(f"Cleanup error: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        })

# URL analysis functions
def extract_features_from_url(url):
    """
    Extract phishing detection features from a URL
    This is a simplified version that makes educated guesses about features
    In a real-world scenario, more sophisticated analysis would be performed
    """
    try:
        features = {}
        for feature in FEATURES:
            features[feature["name"]] = feature["default"]
        reasons = {}
        
        # Normalize URL
        if not url.startswith(('http://', 'https://')):
            url = 'http://' + url
            
        # Parse the URL
        parsed_url = urlparse(url)
        domain = parsed_url.netloc
        path = parsed_url.path
        
        # Check for IP address in domain
        ip_pattern = re.compile(r'^(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(:\d+)?$')
        if ip_pattern.match(domain):
            features["having_ip_address"] = -1
            reasons["having_ip_address"] = "Regex found IPv4 address → -1"
        else:
            features["having_ip_address"] = 1
            
        # Check URL length
        if len(url) < 54:
            features["url_length"] = 1
            reasons["url_length"] = "len(url) < 54 → 1 (legitimate)"
        elif len(url) >= 54 and len(url) <= 75:
            features["url_length"] = 0
            reasons["url_length"] = "54 ≤ len(url) ≤ 75 → 0 (suspicious)"
        else:
            features["url_length"] = -1
            reasons["url_length"] = "len(url) > 75 → -1 (phishing)"
            
        # Check for shortening service
        shortening_services = ['bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'is.gd']
        if any(service in domain for service in shortening_services):
            features["shortining_service"] = -1
        else:
            features["shortining_service"] = 1
            
        # Check for @ symbol in URL
        if '@' in url:
            features["having_at_symbol"] = -1
            reasons["having_at_symbol"] = "Found '@' in URL"
        else:
            features["having_at_symbol"] = 1
            
        # Check for double slash redirect
        if re.findall(r'//.*/', url):
            features["double_slash_redirecting"] = -1
        else:
            features["double_slash_redirecting"] = 1
            
        # Check for prefix/suffix
        if '-' in domain:
            features["prefix_suffix"] = -1
        else:
            features["prefix_suffix"] = 1
            
        # Check subdomain count
        subdomain_count = domain.count('.')
        if subdomain_count <= 1:
            features["having_sub_domain"] = 1
        elif subdomain_count == 2:
            features["having_sub_domain"] = 0
        else:
            features["having_sub_domain"] = -1
            
        # Check for https
        if parsed_url.scheme == 'https':
            features["sslfinal_state"] = 1
        else:
            features["sslfinal_state"] = -1
            
        # Check for domain age (simplified)
        features["domain_registeration_length"] = 1  # Assume valid
        features["age_of_domain"] = 1  # Assume old domain
        
        # Check for port
        if ":" in domain:
            features["port"] = -1
        else:
            features["port"] = 1
            
        # Check for https token in domain
        if 'https' in domain or 'http' in domain:
            features["https_token"] = -1
        else:
            features["https_token"] = 1
        
        # Other features (simplified estimates)
        features["favicon"] = 1  # Assume from same domain
        features["request_url"] = 1  # Assume resources from same domain
        features["url_of_anchor"] = 1  # Assume links to same domain
        features["links_in_tags"] = 1  # Assume links in tags to same domain
        features["sfh"] = 1  # Assume form actions to same domain
        features["submitting_to_email"] = 1  # Assume no email submission
        features["abnormal_url"] = 1  # Assume normal URL
        features["redirect"] = 0  # Assume no redirects
        features["on_mouseover"] = 1  # Assume no mouseover manipulation
        features["rightclick"] = 1  # Assume right-click enabled
        features["popupwidnow"] = 1  # Assume no popups
        features["iframe"] = 1  # Assume no iframes
        features["dnsrecord"] = 1  # Assume DNS record exists
        features["web_traffic"] = 1  # Assume high traffic
        features["page_rank"] = 1  # Assume good rank
        features["google_index"] = 1  # Assume indexed
        features["links_pointing_to_page"] = 1  # Assume many links
        features["statistical_report"] = 1  # Assume not reported
        
        # Try making a request to check some features
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'
            }
            response = requests.get(url, headers=headers, timeout=3, verify=False)
            
            # Check for redirects
            if response.status_code in [301,302] or len(response.history) > 0:
                features["redirect"] = 1
                reasons["redirect"] = "HTTP redirect detected"
                
            # Check for suspicious content (very simplified)
            content = response.text.lower()
            if 'login' in content and ('password' in content or 'user' in content):
                features["abnormal_url"] = 0
                reasons["abnormal_url"] = "Login/password keywords in page"
                
            if 'iframe' in content:
                features["iframe"] = -1
                reasons["iframe"] = "<iframe> tag found in page"
                
        except:
            # If request fails, be suspicious
            features["web_traffic"] = -1
            reasons["web_traffic"] = "Failed to fetch page content"
            
        return features, reasons
        
    except Exception as e:
        logger.error(f"Error extracting features from URL: {e}")
        # Return default features if there's an error
        return {feature["name"]: feature["default"] for feature in FEATURES}, {}

@app.route('/analyze-url', methods=['POST'])
def analyze_url():
    try:
        data = request.get_json()
        url = data.get('url', '')
        
        if not url:
            return jsonify({"error": "No URL provided"})
            
        # Extract features from URL
        features, reasons = extract_features_from_url(url)
        
        if dv is None or model is None:
            return jsonify({
                "error": "Model not loaded. Please train the model first.",
                "features": features,
                "explanations": reasons
            })
        
        # Prepare features analogous to training
        transformed = {}
        feature_names = getattr(dv, "feature_names_", [])
        for key, value in features.items():
            is_categorical = any(fn.startswith(f"{key}=") for fn in feature_names)
            if is_categorical or key in feature_names:
                transformed[key] = str(value) if is_categorical else value
            else:
                logger.warning(f"Feature '{key}' not found in DictVectorizer vocabulary. Skipping.")

        # Transform the features for prediction
        X = dv.transform([transformed])
        
        # Make prediction using original project logic
        y_pred = model.predict_proba(X)[0, 1]
        is_phishing = y_pred < 0.5
        
        return jsonify({
            "url": url,
            "legitimacy_probability": float(y_pred),
            "is_phishing": bool(is_phishing),
            "features": features,
            "explanations": reasons
        })
        
    except Exception as e:
        logger.error(f"URL analysis error: {e}")
        return jsonify({"error": str(e)})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

def open_browser():
    """Open browser after a short delay"""
    time.sleep(1.5)
    url = "http://localhost:9696"
    webbrowser.open(url)

if __name__ == '__main__':
    # Print welcome message and instructions
    print("\n" + "=" * 70)
    print("PHISHING WEBSITE DETECTOR".center(70))
    print("=" * 70)
    print("\nStarting web interface on http://localhost:9696")
    print("A browser window will open automatically in a few seconds.")
    print("If the browser doesn't open, please navigate to: http://localhost:9696\n")
    print("Available endpoints:")
    print(" - GET  /                   : Web interface")
    print(" - POST /predict            : Analyze website features")
    print(" - POST /analyze-url        : Analyze URL directly")
    print(" - GET  /health             : Health check")
    print(" - POST /train              : Train a new model")
    print("\nPress CTRL+C to stop the server when finished.")
    print("=" * 70 + "\n")
    
    # Open browser automatically
    threading.Thread(target=open_browser).start()
    
    # Run the Flask app
    app.run(host='0.0.0.0', port=9696, debug=False)

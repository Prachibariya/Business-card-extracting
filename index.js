const express = require('express');
const multer = require('multer');
const Tesseract = require('tesseract.js');
const fs = require('fs');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const Jimp = require('jimp');
const app = express();
const PORT = process.env.PORT || 3002;

// Add error handling for uncaught exceptions
process.on('uncaughtException', (err) => {
  console.error('Uncaught Exception:', err);
});

process.on('unhandledRejection', (reason, promise) => {
  console.error('Unhandled Rejection at:', promise, 'reason:', reason);
});

// Configuration
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || "AIzaSyDHhT8Z5q2Kx9Zf3rO1MbN7Vg6eR4tP2aW"; // Replace with your actual API key
let genAI = null;
let useGemini = false;

// Initialize Gemini if API key is available
if (GEMINI_API_KEY && GEMINI_API_KEY !== "your-api-key-here") {
  try {
    genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
    useGemini = true;
    console.log('✅ Gemini API initialized');
  } catch (error) {
    console.log('❌ Gemini API initialization failed:', error.message);
    useGemini = false;
  }
} else {
  console.log('⚠️  No Gemini API key found, using regex fallback');
  useGemini = false;
}

// Image preprocessing function
async function preprocessImage(imagePath) {
  try {
    const image = await Jimp.read(imagePath);
    await image
      .grayscale()
      .contrast(0.7)
      .normalize()
      .resize(1000, Jimp.AUTO)
      .writeAsync(imagePath);
    return true;
  } catch (error) {
    console.error('Image preprocessing error:', error);
    return false;
  }
}

// Multer configuration
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    const uploadDir = 'uploads/';
    if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => cb(null, `${Date.now()}-${file.originalname}`)
});

const upload = multer({
  storage,
  fileFilter: (req, file, cb) => {
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/gif', 'image/webp'];
    if (allowedTypes.includes(file.mimetype)) cb(null, true);
    else cb(new Error('Only image files (JPEG, PNG, GIF, WebP) are allowed'));
  },
  limits: { fileSize: 10 * 1024 * 1024 } // 10MB max
});

// Gemini AI analysis function
async function analyzeTextWithGemini(rawText) {
  if (!useGemini || !genAI) {
    throw new Error('Gemini API not available');
  }

  try {
    const model = genAI.getGenerativeModel({ model: "gemini-pro" });

    const prompt = `
      Analyze the following text from a business card and extract structured information.
      Return ONLY a valid JSON object with these exact fields:
      {
        "name": "person's full name",
        "position": "job title or role",
        "company": "company/organization name",
        "email": "email address",
        "phone": "phone number",
        "website": "website URL",
        "address": "physical address",
        "additional_info": "any other relevant information"
      }
      
      Text to analyze: "${rawText}"
      
      Rules:
      - If a field is not found, use empty string ""
      - Ensure phone numbers are properly formatted
      - Clean up any OCR errors in email addresses
      - Return only the JSON object, no additional text
    `;

    const result = await model.generateContent(prompt);
    const response = await result.response;
    let responseText = response.text();
    
    // Clean up response to extract JSON
    responseText = responseText.replace(/```json/g, '').replace(/```/g, '').trim();
    
    // Try to parse JSON
    const parsedData = JSON.parse(responseText);
    return parsedData;
    
  } catch (error) {
    console.error('Gemini API error:', error);
    throw new Error(`Gemini analysis failed: ${error.message}`);
  }
}

// Enhanced regex-based extraction (fallback)
function extractBusinessCardDataWithRegex(text) {
  console.log('Using regex fallback for text extraction');
  
  const lines = text
    .split('\n')
    .map(l => l.trim())
    .filter(l => l.length > 1);

  const data = {
    name: '',
    position: '',
    company: '',
    email: '',
    phone: '',
    website: '',
    address: '',
    additional_info: '',
    extraction_method: 'regex_fallback'
  };

  // Enhanced regex patterns
  const emailRegex = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
  const phoneRegex = /(\+?\d{1,4}[-.\s()]?)?\(?\d{3}\)?[-.\s()]?\d{3}[-.\s()]?\d{4}|\+?\d{10,15}/g;
  const websiteRegex = /(https?:\/\/)?(www\.)?[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(\.[a-zA-Z]{2,})?/gi;
  
  // Extract email
  const emails = text.match(emailRegex);
  if (emails && emails.length > 0) {
    data.email = emails[0];
  }

  // Extract phone
  const phones = text.match(phoneRegex);
  if (phones && phones.length > 0) {
    data.phone = phones[0].replace(/\s+/g, ' ').trim();
  }

  // Extract website
  const websites = text.match(websiteRegex);
  if (websites && websites.length > 0) {
    data.website = websites[0];
  }

  // Extract company (lines with company indicators or all caps)
  const companyKeywords = ['LLC', 'INC', 'CORP', 'LTD', 'CO', 'COMPANY', 'CORPORATION', 'LIMITED', 'TECH', 'TECHNOLOGIES', 'SOLUTIONS', 'SERVICES', 'GROUP', 'ASSOCIATES', 'PARTNERS'];
  const companyLine = lines.find(line => {
    const upperLine = line.toUpperCase();
    return (line === line.toUpperCase() && line.length > 3) ||
           companyKeywords.some(keyword => upperLine.includes(keyword));
  });
  if (companyLine) data.company = companyLine;

  // Extract name (line with 2-4 capitalized words, not containing special chars)
  const namePattern = /^[A-Z][a-z]+([\s,]+[A-Z][a-z]*)*$/;
  const nameLine = lines.find(line => 
    namePattern.test(line) && 
    line.split(/\s+/).length >= 2 && 
    line.split(/\s+/).length <= 4 &&
    !emailRegex.test(line) &&
    !phoneRegex.test(line) &&
    !websiteRegex.test(line)
  );
  if (nameLine) data.name = nameLine;

  // Extract position/title
  const positionKeywords = ['CEO', 'CTO', 'CFO', 'PRESIDENT', 'VICE PRESIDENT', 'VP', 'MANAGER', 'DIRECTOR', 'SENIOR', 'LEAD', 'HEAD', 'CHIEF', 'COORDINATOR', 'SUPERVISOR', 'ANALYST', 'CONSULTANT', 'ENGINEER', 'DEVELOPER', 'DESIGNER', 'ARCHITECT', 'SPECIALIST'];
  const positionLine = lines.find(line => 
    positionKeywords.some(keyword => line.toUpperCase().includes(keyword)) &&
    line !== data.company &&
    line !== data.name
  );
  if (positionLine) data.position = positionLine;

  // Extract address (lines with address indicators)
  const addressKeywords = ['STREET', 'ST', 'ROAD', 'RD', 'AVENUE', 'AVE', 'BOULEVARD', 'BLVD', 'DRIVE', 'DR', 'LANE', 'LN', 'SUITE', 'STE', 'FLOOR', 'FL'];
  const addressLines = lines.filter(line => {
    const upperLine = line.toUpperCase();
    return (/\d+/.test(line) && addressKeywords.some(keyword => upperLine.includes(keyword))) ||
           (/\d{5}(-\d{4})?/.test(line)) || // ZIP code
           (line.includes(',') && /\d/.test(line));
  });
  if (addressLines.length > 0) {
    data.address = addressLines.join(', ');
  }

  // Additional info (remaining significant lines)
  const usedLines = [data.name, data.company, data.position, data.email, data.phone, data.website, data.address];
  const additionalLines = lines.filter(line => 
    !usedLines.some(used => used && line.includes(used)) &&
    line.length > 3 &&
    !emailRegex.test(line) &&
    !phoneRegex.test(line) &&
    !websiteRegex.test(line)
  );
  if (additionalLines.length > 0) {
    data.additional_info = additionalLines.slice(0, 3).join(' | ');
  }

  return data;
}

// Main extraction function with fallback
async function extractBusinessCardData(rawText) {
  if (useGemini) {
    try {
      console.log('Attempting Gemini AI analysis...');
      const geminiResult = await analyzeTextWithGemini(rawText);
      geminiResult.extraction_method = 'gemini_ai';
      geminiResult.raw_text = rawText;
      return geminiResult;
    } catch (error) {
      console.log('Gemini failed, falling back to regex:', error.message);
    }
  }
  
  // Fallback to regex extraction
  const regexResult = extractBusinessCardDataWithRegex(rawText);
  regexResult.raw_text = rawText;
  return regexResult;
}

// Routes
app.get('/', (req, res) => {
  res.send(`
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Business Card Extractor Pro</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: #333;
      padding: 20px;
      min-height: 100vh;
      display: flex;
      justify-content: center;
      align-items: center;
    }
    .container {
      width: 100%;
      max-width: 700px;
      background: rgba(255, 255, 255, 0.95);
      border-radius: 20px;
      box-shadow: 0 20px 40px rgba(0,0,0,0.1);
      padding: 40px;
    }
    h1 {
      text-align: center;
      margin-bottom: 10px;
      font-size: clamp(1.8rem, 4vw, 2.5rem);
      background: linear-gradient(135deg, #667eea, #764ba2);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      font-weight: bold;
    }
    .subtitle {
      text-align: center;
      color: #666;
      margin-bottom: 30px;
      font-size: 1.1rem;
    }
    .ai-status {
      text-align: center;
      padding: 10px;
      border-radius: 10px;
      margin-bottom: 20px;
      font-weight: bold;
    }
    .ai-enabled { background: #d4edda; color: #155724; }
    .ai-disabled { background: #f8d7da; color: #721c24; }
    form {
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    .upload-section {
      border: 2px dashed #ccc;
      border-radius: 15px;
      padding: 30px;
      text-align: center;
      background: #f9f9f9;
      transition: all 0.3s ease;
    }
    .upload-section:hover {
      border-color: #667eea;
      background: #f0f4ff;
    }
    input[type="file"] {
      margin: 10px 0;
      padding: 12px;
      border-radius: 10px;
      border: 1px solid #ddd;
      font-size: 1rem;
      width: 100%;
    }
    .button-group {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      justify-content: center;
    }
    button {
      padding: 14px 24px;
      border: none;
      border-radius: 10px;
      font-weight: bold;
      cursor: pointer;
      font-size: 1rem;
      transition: all 0.3s ease;
      flex: 1;
      min-width: 140px;
    }
    .btn-primary {
      background: linear-gradient(135deg, #667eea, #764ba2);
      color: white;
    }
    .btn-secondary {
      background: #6c757d;
      color: white;
    }
    .btn-success {
      background: #28a745;
      color: white;
    }
    button:hover {
      transform: translateY(-2px);
      box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    video, canvas {
      width: 100%;
      max-width: 400px;
      border-radius: 10px;
      margin: 10px auto;
      display: block;
    }
    .result {
      margin-top: 30px;
      padding: 25px;
      background: white;
      border-radius: 15px;
      box-shadow: 0 5px 15px rgba(0,0,0,0.1);
      display: none;
    }
    .result h3 {
      color: #667eea;
      margin-bottom: 15px;
      font-size: 1.3rem;
    }
    .data-grid {
      display: grid;
      gap: 15px;
      margin-top: 20px;
    }
    .data-item {
      display: flex;
      border-bottom: 1px solid #eee;
      padding-bottom: 10px;
    }
    .data-label {
      font-weight: bold;
      color: #333;
      min-width: 120px;
      text-transform: capitalize;
    }
    .data-value {
      color: #555;
      word-break: break-word;
    }
    .loading {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      font-weight: bold;
      color: #667eea;
    }
    .spinner {
      border: 3px solid #f3f3f3;
      border-top: 3px solid #667eea;
      border-radius: 50%;
      width: 20px;
      height: 20px;
      animation: spin 1s linear infinite;
    }
    @keyframes spin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
    }
    .error {
      background: #f8d7da;
      color: #721c24;
      padding: 15px;
      border-radius: 10px;
      margin-top: 10px;
    }
    @media (max-width: 600px) {
      .container { padding: 20px; }
      .button-group { flex-direction: column; }
      button { min-width: auto; }
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>🏢 Business Card Extractor Pro</h1>
    <p class="subtitle">Extract contact information from business cards using AI</p>
    
    <div class="ai-status ${useGemini ? 'ai-enabled' : 'ai-disabled'}">
      ${useGemini ? '🤖 AI-Powered Analysis Enabled (Gemini)' : '📝 Regex-Based Analysis (AI Unavailable)'}
    </div>

    <form id="uploadForm" enctype="multipart/form-data">
      <div class="upload-section">
        <h3>📤 Upload Business Card</h3>
        <input type="file" id="cardImage" name="cardImage" accept="image/*">
        
        <div class="button-group">
          <button type="button" id="openCamera" class="btn-secondary">📸 Use Camera</button>
          <button type="submit" class="btn-primary">🔍 Extract Data</button>
        </div>
      </div>

      <video id="camera" autoplay playsinline style="display:none;"></video>
      <button type="button" id="capture" class="btn-success" style="display:none;">📷 Capture Photo</button>
      <canvas id="canvas" style="display:none;"></canvas>
    </form>

    <div class="result" id="result">
      <h3>📋 Extracted Information</h3>
      <div id="resultContent"></div>
    </div>
  </div>

  <script>
    const fileInput = document.getElementById('cardImage');
    const form = document.getElementById('uploadForm');
    const video = document.getElementById('camera');
    const canvas = document.getElementById('canvas');
    const captureBtn = document.getElementById('capture');
    const openCameraBtn = document.getElementById('openCamera');
    const resultDiv = document.getElementById('result');
    const resultContent = document.getElementById('resultContent');

    let stream;

    // Open Camera
    openCameraBtn.addEventListener('click', async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ 
          video: { facingMode: "environment", width: 1280, height: 720 } 
        });
        video.srcObject = stream;
        video.style.display = 'block';
        captureBtn.style.display = 'inline-block';
        openCameraBtn.textContent = '❌ Close Camera';
        openCameraBtn.onclick = closeCamera;
      } catch (err) {
        alert('Camera access denied: ' + err.message);
      }
    });

    function closeCamera() {
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
      video.style.display = 'none';
      captureBtn.style.display = 'none';
      openCameraBtn.textContent = '📸 Use Camera';
      openCameraBtn.onclick = openCameraBtn.addEventListener.bind(openCameraBtn, 'click');
    }

    // Capture Photo
    captureBtn.addEventListener('click', () => {
      const context = canvas.getContext('2d');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);

      canvas.toBlob(blob => {
        const file = new File([blob], "captured-card.jpg", { type: "image/jpeg" });
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        fileInput.files = dataTransfer.files;
        
        closeCamera();
        alert("📷 Photo captured successfully! Click 'Extract Data' to analyze.");
      }, 'image/jpeg', 0.8);
    });

    // Display results
    function displayResults(data) {
      const fields = ['name', 'position', 'company', 'email', 'phone', 'website', 'address', 'additional_info'];
      let html = '<div class="data-grid">';
      
      fields.forEach(field => {
        if (data[field] && data[field].trim() !== '') {
          html += \`
            <div class="data-item">
              <div class="data-label">\${field.replace('_', ' ')}:</div>
              <div class="data-value">\${data[field]}</div>
            </div>
          \`;
        }
      });
      
      if (data.extraction_method) {
        html += \`
          <div class="data-item">
            <div class="data-label">Method:</div>
            <div class="data-value">\${data.extraction_method}</div>
          </div>
        \`;
      }
      
      html += '</div>';
      
      if (data.raw_text) {
        html += \`
          <details style="margin-top: 20px;">
            <summary style="cursor: pointer; font-weight: bold;">🔍 View Raw OCR Text</summary>
            <pre style="background: #f8f9fa; padding: 15px; border-radius: 8px; margin-top: 10px; white-space: pre-wrap; font-size: 0.9rem;">\${data.raw_text}</pre>
          </details>
        \`;
      }
      
      resultContent.innerHTML = html;
    }

    // Form Submit
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      
      if (!fileInput.files[0]) {
        alert('Please select or capture an image first!');
        return;
      }

      const formData = new FormData();
      formData.append('cardImage', fileInput.files[0]);
      
      resultContent.innerHTML = '<div class="loading"><div class="spinner"></div>Processing image and extracting data...</div>';
      resultDiv.style.display = 'block';
      
      try {
        const response = await fetch('/extract-card', {
          method: 'POST',
          body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
          displayResults(result.data);
        } else {
          resultContent.innerHTML = \`<div class="error">❌ Error: \${result.error}</div>\`;
        }
      } catch (error) {
        resultContent.innerHTML = \`<div class="error">❌ Network Error: \${error.message}</div>\`;
      }
    });
  </script>
</body>
</html>
  `);
});

// Main extraction endpoint
app.post('/extract-card', upload.single('cardImage'), async (req, res) => {
  let imagePath = null;
  
  try {
    if (!req.file) {
      return res.status(400).json({ 
        success: false, 
        error: 'No image file provided' 
      });
    }

    imagePath = req.file.path;
    console.log('Processing image:', imagePath);

    // Preprocess image (optional, will continue even if fails)
    console.log('🖼️  Preprocessing image...');
    await preprocessImage(imagePath);

    // Extract text with Tesseract
    console.log('🔍 Starting OCR text extraction...');
    
    const { data: { text } } = await Tesseract.recognize(imagePath, 'eng', {
      logger: info => {
        if (info.status === 'recognizing text') {
          console.log(`OCR Progress: ${Math.round(info.progress * 100)}%`);
        }
      }
    });

    if (!text || text.trim().length < 3) {
      throw new Error('No readable text found in the image. Please ensure the image is clear and contains text.');
    }

    console.log('✅ OCR completed successfully');
    console.log('📝 Extracted text length:', text.length);

    // Extract business card data
    console.log('🧠 Analyzing extracted text...');
    const extractedData = await extractBusinessCardData(text);

    // Clean up uploaded file
    if (fs.existsSync(imagePath)) {
      fs.unlinkSync(imagePath);
      console.log('🗑️  Temporary file cleaned up');
    }

    res.json({
      success: true,
      data: extractedData,
      timestamp: new Date().toISOString(),
      ai_used: useGemini
    });

  } catch (error) {
    console.error('Extraction error:', error);
    
    // Clean up file on error
    if (imagePath && fs.existsSync(imagePath)) {
      fs.unlinkSync(imagePath);
    }

    res.status(500).json({
      success: false,
      error: 'Failed to process business card',
      details: error.message,
      timestamp: new Date().toISOString()
    });
  }
});

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({
    status: 'OK',
    service: 'Business Card Extractor Pro',
    ai_enabled: useGemini,
    timestamp: new Date().toISOString()
  });
});

// API status endpoint
app.get('/api/status', (req, res) => {
  res.json({
    gemini_available: useGemini,
    extraction_methods: useGemini ? ['gemini_ai', 'regex_fallback'] : ['regex_fallback'],
    supported_formats: ['JPEG', 'PNG', 'GIF', 'WebP'],
    max_file_size: '10MB'
  });
});

// Error handling middleware
app.use((err, req, res, next) => {
  console.error('Server error:', err);
  
  if (err instanceof multer.MulterError) {
    if (err.code === 'LIMIT_FILE_SIZE') {
      return res.status(400).json({
        success: false,
        error: 'File size too large. Maximum size is 10MB.'
      });
    }
    return res.status(400).json({
      success: false,
      error: `File upload error: ${err.message}`
    });
  }

  res.status(500).json({
    success: false,
    error: 'Internal server error',
    details: err.message
  });
});

// Start server with better error handling
const server = app.listen(PORT, '0.0.0.0', (err) => {
  if (err) {
    console.error('❌ Failed to start server:', err);
    process.exit(1);
  }
  console.log(`🚀 Business Card Extractor Pro running on http://localhost:${PORT}`);
  console.log(`🤖 AI Status: ${useGemini ? 'Gemini Enabled' : 'Regex Fallback Only'}`);
  console.log(`📁 Upload directory: uploads/`);
  console.log('🔄 Server is ready and waiting for requests...');
});

// Handle server errors
server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(`❌ Port ${PORT} is already in use. Please try a different port.`);
    console.log('💡 Try running: PORT=3001 node app.js');
  } else {
    console.error('❌ Server error:', err);
  }
  process.exit(1);
});

module.exports = app;
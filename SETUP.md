# AI Soil Analysis System - Setup Guide

## 🚀 Quick Start

### 1. Backend Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Set up environment variables
export GEMINI_API_KEY="your_gemini_api_key_here"

# Start the backend server
python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start the development server
npm run dev
```

### 3. Access the Application

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

## 🔑 Gemini API Key Setup

### Getting Your API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the generated API key

### Setting the API Key

**Option 1: Environment Variable (Recommended)**
```bash
export GEMINI_API_KEY="your_api_key_here"
```

**Option 2: Create .env file**
```bash
echo "GEMINI_API_KEY=your_api_key_here" > .env
```

**Option 3: Windows PowerShell**
```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

## 🎯 Features

### ✨ Fully Agentic AI System
- **Dynamic Prompt Engineering**: AI adapts its analysis approach based on input content
- **Self-Improving**: Continuously learns from analysis patterns
- **Multi-Modal Analysis**: Supports images, videos, documents, and more
- **Enterprise-Grade**: Professional analysis with confidence scoring

### 📱 Modern Interface
- **Split Layout**: Upload on left, AI analysis on right
- **Real-time Processing**: Live analysis with progress indicators
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Professional UI**: Enterprise-grade user experience

### 🧠 AI Capabilities
- **Visual Analysis**: Computer vision for soil images
- **Document Processing**: Extract insights from soil reports
- **Video Analysis**: Temporal soil condition assessment
- **Comprehensive Insights**: Expert analysis with actionable recommendations

## 🔧 Technical Architecture

### Backend Components
- **AgenticAIEngine**: Fully autonomous AI with dynamic prompts
- **DataProcessingPipeline**: Real-time data validation and quality assessment
- **AdvancedPromptEngine**: Context-aware prompt generation
- **FastAPI**: High-performance async API server

### Frontend Components
- **Next.js**: React framework with server-side rendering
- **Tailwind CSS**: Utility-first styling
- **TypeScript**: Type-safe development
- **Axios**: HTTP client for API communication

## 📊 Analysis Types

### 1. Image Analysis
- Soil texture and color assessment
- Organic matter detection
- Moisture level estimation
- Vegetation health indicators

### 2. Video Analysis
- Temporal soil behavior patterns
- Drainage and settling analysis
- Dynamic process observation
- Environmental impact assessment

### 3. Document Analysis
- Soil test result extraction
- Nutrient level parsing
- Historical data analysis
- Management practice evaluation

## 🎨 UI Features

### Upload Interface
- **Drag & Drop**: Easy file upload
- **Multiple Formats**: Images, videos, documents
- **Preview**: Real-time file preview
- **Validation**: File type and size checking

### Analysis Results
- **Input Analysis**: Content type and quality assessment
- **Soil Health Score**: Comprehensive health rating
- **Nutrient Analysis**: Detailed nutrient breakdown
- **Risk Assessment**: Erosion, compaction, contamination risks
- **AI Insights**: Expert analysis and predictions
- **Recommendations**: Actionable improvement strategies

## 🚨 Troubleshooting

### Common Issues

**1. "Agentic AI Engine not available"**
- Ensure GEMINI_API_KEY is set correctly
- Check API key validity at Google AI Studio
- Verify internet connection

**2. Frontend build errors**
- Run `npm install` in frontend directory
- Check Node.js version (requires 18+)
- Clear npm cache: `npm cache clean --force`

**3. Backend startup issues**
- Install all requirements: `pip install -r requirements.txt`
- Check Python version (requires 3.8+)
- Verify port 8000 is available

### Performance Tips

- **Large Files**: For files >10MB, processing may take longer
- **API Limits**: Gemini has rate limits; avoid rapid successive requests
- **Memory**: Ensure sufficient RAM for video processing

## 🔒 Security Notes

- Keep your Gemini API key secure
- Don't commit API keys to version control
- Use environment variables for sensitive data
- Consider API key rotation for production

## 📈 Monitoring

### Performance Metrics
- Analysis success rate
- Average processing time
- AI confidence scores
- User satisfaction tracking

### Logs
- Backend logs: `logs/soil_ai.log`
- Frontend logs: Browser console
- API logs: FastAPI automatic logging

## 🎯 Next Steps

1. **Upload Content**: Try uploading soil images or documents
2. **Review Analysis**: Examine the comprehensive AI insights
3. **Implement Recommendations**: Follow the actionable suggestions
4. **Monitor Progress**: Track soil health improvements over time

## 💡 Tips for Best Results

- **High-Quality Images**: Use clear, well-lit soil photos
- **Multiple Angles**: Upload different perspectives for comprehensive analysis
- **Context Information**: Include location and timing details when possible
- **Regular Monitoring**: Analyze soil conditions periodically for trends

---

**Need Help?** Check the API documentation at http://localhost:8000/docs or review the logs for detailed error information.

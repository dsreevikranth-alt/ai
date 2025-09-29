"""
Enterprise Soil Analysis AI System - Main Application
====================================================

FastAPI application entry point for the enterprise soil analysis AI system.
Provides RESTful API endpoints for soil analysis using Google Gemini 2.0 Flash.

Author: Enterprise AI Solutions
Version: 2.0
"""

import os
import asyncio
import logging
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import uvicorn
import tempfile
import shutil
import os

from enterprise_soil_ai import EnterpriseSoilAnalyzer, SoilAnalysisRequest, SoilAnalysisResult
from data_processing_pipeline import DataProcessor
from advanced_prompt_engine import AdvancedPromptEngine, PromptContext, PromptType
from agentic_ai_engine import AgenticAIEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/soil_ai.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Global variables for application state
analyzer: Optional[EnterpriseSoilAnalyzer] = None
data_processor: Optional[DataProcessor] = None
prompt_engine: Optional[AdvancedPromptEngine] = None
agentic_ai: Optional[AgenticAIEngine] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global analyzer, data_processor, prompt_engine, agentic_ai
    
    # Startup
    logger.info("Starting Enterprise Soil Analysis AI System...")
    
    try:
        # Initialize components
        analyzer = EnterpriseSoilAnalyzer()
        data_processor = DataProcessor()
        prompt_engine = AdvancedPromptEngine()
        
        # Initialize agentic AI engine
        gemini_api_key = os.getenv('GEMINI_API_KEY')
        if gemini_api_key:
            agentic_ai = AgenticAIEngine(gemini_api_key)
            logger.info("Agentic AI Engine initialized successfully")
        else:
            logger.warning("GEMINI_API_KEY not found - Agentic AI Engine not initialized")
        
        logger.info("All components initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Enterprise Soil Analysis AI System...")

# Create FastAPI application
app = FastAPI(
    title="Enterprise Soil Analysis AI System",
    description="Comprehensive soil health assessment using Google Gemini 2.0 Flash and LangGraph",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"]  # Configure appropriately for production
)

# Pydantic models
class AnalysisRequest(BaseModel):
    """Request model for soil analysis"""
    latitude: float = Field(..., ge=-90, le=90, description="Latitude coordinate")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude coordinate")
    depth_cm: int = Field(30, ge=0, le=200, description="Soil depth in centimeters")
    analysis_type: str = Field("comprehensive", description="Type of analysis to perform")
    include_recommendations: bool = Field(True, description="Include recommendations in analysis")
    include_historical_data: bool = Field(True, description="Include historical data")
    
    @validator('analysis_type')
    def validate_analysis_type(cls, v):
        valid_types = ["comprehensive", "nutrient", "sustainability", "risk"]
        if v not in valid_types:
            raise ValueError(f"analysis_type must be one of {valid_types}")
        return v

class BatchAnalysisRequest(BaseModel):
    """Request model for batch soil analysis"""
    locations: List[Dict[str, Any]] = Field(..., description="List of locations to analyze")
    analysis_type: str = Field("comprehensive", description="Type of analysis to perform")
    include_recommendations: bool = Field(True, description="Include recommendations in analysis")

class AnalysisResponse(BaseModel):
    """Response model for soil analysis"""
    success: bool
    data: Optional[SoilAnalysisResult] = None
    error: Optional[str] = None
    processing_time: Optional[float] = None
    timestamp: str

class HealthResponse(BaseModel):
    """Health check response model"""
    status: str
    timestamp: str
    version: str
    components: Dict[str, str]

# Dependency functions
async def get_analyzer() -> EnterpriseSoilAnalyzer:
    """Get the soil analyzer instance"""
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")
    return analyzer

async def get_data_processor() -> DataProcessor:
    """Get the data processor instance"""
    if data_processor is None:
        raise HTTPException(status_code=503, detail="Data processor not initialized")
    return data_processor

async def get_prompt_engine() -> AdvancedPromptEngine:
    """Get the prompt engine instance"""
    if prompt_engine is None:
        raise HTTPException(status_code=503, detail="Prompt engine not initialized")
    return prompt_engine

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Enterprise Soil Analysis AI System",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    components = {}
    
    # Check analyzer
    if analyzer is not None:
        components["analyzer"] = "healthy"
    else:
        components["analyzer"] = "unhealthy"
    
    # Check data processor
    if data_processor is not None:
        components["data_processor"] = "healthy"
    else:
        components["data_processor"] = "unhealthy"
    
    # Check prompt engine
    if prompt_engine is not None:
        components["prompt_engine"] = "healthy"
    else:
        components["prompt_engine"] = "unhealthy"
    
    # Determine overall status
    overall_status = "healthy" if all(status == "healthy" for status in components.values()) else "unhealthy"
    
    return HealthResponse(
        status=overall_status,
        timestamp=datetime.now(timezone.utc).isoformat(),
        version="2.0.0",
        components=components
    )

@app.get("/ready")
async def readiness_check():
    """Readiness check endpoint"""
    if analyzer is None or data_processor is None or prompt_engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    return {"status": "ready", "timestamp": datetime.now(timezone.utc).isoformat()}

@app.get("/live")
async def liveness_check():
    """Liveness check endpoint"""
    return {"status": "alive", "timestamp": datetime.now(timezone.utc).isoformat()}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_soil(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
    analyzer_instance: EnterpriseSoilAnalyzer = Depends(get_analyzer)
):
    """Perform comprehensive soil analysis"""
    start_time = datetime.now()
    
    try:
        logger.info(f"Starting soil analysis for {request.latitude}, {request.longitude}")
        
        # Convert request to internal format
        analysis_request = SoilAnalysisRequest(
            latitude=request.latitude,
            longitude=request.longitude,
            depth_cm=request.depth_cm,
            analysis_type=request.analysis_type,
            include_recommendations=request.include_recommendations,
            include_historical_data=request.include_historical_data
        )
        
        # Perform analysis
        result = await analyzer_instance.analyze_soil(analysis_request)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"Analysis completed in {processing_time:.2f} seconds")
        
        return AnalysisResponse(
            success=True,
            data=result,
            processing_time=processing_time,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error in soil analysis: {e}")
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return AnalysisResponse(
            success=False,
            error=str(e),
            processing_time=processing_time,
            timestamp=datetime.now(timezone.utc).isoformat()
        )

@app.post("/batch-analyze", response_model=Dict[str, Any])
async def batch_analyze_soil(
    request: BatchAnalysisRequest,
    background_tasks: BackgroundTasks,
    analyzer_instance: EnterpriseSoilAnalyzer = Depends(get_analyzer)
):
    """Perform batch soil analysis for multiple locations"""
    start_time = datetime.now()
    results = []
    
    try:
        logger.info(f"Starting batch analysis for {len(request.locations)} locations")
        
        # Process each location
        for i, location in enumerate(request.locations):
            try:
                analysis_request = SoilAnalysisRequest(
                    latitude=location["latitude"],
                    longitude=location["longitude"],
                    depth_cm=location.get("depth_cm", 30),
                    analysis_type=request.analysis_type,
                    include_recommendations=request.include_recommendations,
                    include_historical_data=True
                )
                
                result = await analyzer_instance.analyze_soil(analysis_request)
                results.append({
                    "index": i,
                    "location": location,
                    "success": True,
                    "data": result
                })
                
            except Exception as e:
                logger.error(f"Error analyzing location {i}: {e}")
                results.append({
                    "index": i,
                    "location": location,
                    "success": False,
                    "error": str(e)
                })
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            "success": True,
            "total_locations": len(request.locations),
            "successful_analyses": sum(1 for r in results if r["success"]),
            "failed_analyses": sum(1 for r in results if not r["success"]),
            "results": results,
            "processing_time": processing_time,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in batch analysis: {e}")
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            "success": False,
            "error": str(e),
            "processing_time": processing_time,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

@app.post("/analyze/multimedia", response_model=Dict[str, Any])
async def analyze_multimedia(
    file: UploadFile = File(...),
    analysis_type: str = Form(default="multimedia_comprehensive"),
    include_recommendations: bool = Form(default=True),
    include_historical_data: bool = Form(default=True)
):
    """Analyze multimedia content (images, videos, documents) using agentic AI"""
    start_time = datetime.now()
    
    if not agentic_ai:
        raise HTTPException(
            status_code=503, 
            detail="Agentic AI Engine not available. Please ensure GEMINI_API_KEY is configured."
        )
    
    try:
        logger.info(f"Starting multimedia analysis for file: {file.filename}")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.filename}") as temp_file:
            # Copy uploaded file to temporary location
            shutil.copyfileobj(file.file, temp_file)
            temp_file_path = temp_file.name
        
        try:
            # Analyze the multimedia content
            logger.info(f"Calling agentic_ai.analyze_multimedia_content with file: {temp_file_path}, type: {file.content_type}")
            analysis_result = await agentic_ai.analyze_multimedia_content(
                temp_file_path, 
                file.content_type
            )
            
            logger.info(f"Analysis result received: {type(analysis_result)}")
            logger.info(f"Analysis result keys: {list(analysis_result.keys()) if isinstance(analysis_result, dict) else 'Not a dict'}")
            
            processing_time = (datetime.now() - start_time).total_seconds()
            analysis_result['processing_time'] = processing_time
            
            logger.info(f"Multimedia analysis completed in {processing_time:.2f}s")
            
            return {
                "success": True,
                "data": analysis_result,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            
        except Exception as e:
            logger.error(f"Multimedia analysis failed: {e}")
            logger.error(f"Exception type: {type(e)}")
            logger.error(f"Exception details: {str(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise HTTPException(
                status_code=500, 
                detail=f"Multimedia analysis failed: {str(e)}"
            )
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
            except:
                pass
                
    except Exception as e:
        logger.error(f"Multimedia analysis failed: {e}")
        logger.error(f"Exception type: {type(e)}")
        logger.error(f"Exception details: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500, 
            detail=f"Multimedia analysis failed: {str(e)}"
        )

@app.get("/analysis/{analysis_id}")
async def get_analysis_result(analysis_id: str):
    """Get stored analysis result by ID"""
    # This would typically retrieve from a database
    # For now, return a not implemented response
    raise HTTPException(
        status_code=501, 
        detail="Analysis storage and retrieval not yet implemented"
    )

@app.delete("/analysis/{analysis_id}")
async def delete_analysis_result(analysis_id: str):
    """Delete stored analysis result by ID"""
    # This would typically delete from a database
    # For now, return a not implemented response
    raise HTTPException(
        status_code=501, 
        detail="Analysis deletion not yet implemented"
    )

@app.get("/metrics")
async def get_metrics():
    """Get Prometheus metrics"""
    # This would typically return actual metrics
    # For now, return a not implemented response
    raise HTTPException(
        status_code=501, 
        detail="Metrics endpoint not yet implemented"
    )

@app.get("/data-sources")
async def get_data_sources():
    """Get information about available data sources"""
    return {
        "data_sources": [
            {
                "name": "SoilGrids",
                "description": "Global soil property maps",
                "url": "https://rest.isric.org/soilgrids/v2.0/properties/query",
                "coverage": "Global",
                "update_frequency": "Annual"
            },
            {
                "name": "WorldClim",
                "description": "Global climate data",
                "url": "https://www.worldclim.org/data/worldclim21.html",
                "coverage": "Global",
                "update_frequency": "Annual"
            },
            {
                "name": "OpenWeatherMap",
                "description": "Real-time weather data",
                "url": "https://api.openweathermap.org/data/2.5/weather",
                "coverage": "Global",
                "update_frequency": "Real-time"
            }
        ]
    }

@app.get("/analysis-types")
async def get_analysis_types():
    """Get available analysis types"""
    return {
        "analysis_types": [
            {
                "type": "comprehensive",
                "description": "Full soil health assessment with all metrics",
                "includes": ["soil_health_score", "nutrient_analysis", "recommendations", "risk_assessment", "sustainability_metrics"]
            },
            {
                "type": "nutrient",
                "description": "Focus on nutrient analysis and recommendations",
                "includes": ["nutrient_analysis", "fertilizer_recommendations", "deficiency_analysis"]
            },
            {
                "type": "sustainability",
                "description": "Sustainability and environmental impact assessment",
                "includes": ["sustainability_metrics", "carbon_sequestration", "environmental_impact"]
            },
            {
                "type": "risk",
                "description": "Risk assessment and mitigation strategies",
                "includes": ["risk_assessment", "mitigation_strategies", "monitoring_recommendations"]
            }
        ]
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

# Main application entry point
if __name__ == "__main__":
    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    
    # Run the application
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

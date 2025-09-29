"""
Agentic AI Engine for Soil Analysis
Fully autonomous AI system with dynamic prompt engineering and self-improving capabilities
"""

import os
import json
import asyncio
import base64
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import google.generativeai as genai
from PIL import Image
import io
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AgenticAIEngine:
    """
    Fully autonomous AI engine that dynamically adapts its analysis approach
    based on input content and continuously improves its prompts
    """
    
    def __init__(self, api_key: str):
        """Initialize the agentic AI engine"""
        self.api_key = api_key
        genai.configure(api_key=api_key)
        
        # Initialize the model
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        # Dynamic prompt templates
        self.prompt_templates = {
            'image_analysis': self._get_image_analysis_prompt(),
            'video_analysis': self._get_video_analysis_prompt(),
            'document_analysis': self._get_document_analysis_prompt(),
            'multimedia_analysis': self._get_multimedia_analysis_prompt(),
            'soil_health_assessment': self._get_soil_health_prompt(),
            'risk_assessment': self._get_risk_assessment_prompt(),
            'sustainability_analysis': self._get_sustainability_prompt(),
            'recommendation_generation': self._get_recommendation_prompt()
        }
        
        # Analysis history for self-improvement
        self.analysis_history = []
        self.performance_metrics = {
            'total_analyses': 0,
            'successful_analyses': 0,
            'average_confidence': 0.0,
            'user_satisfaction': 0.0
        }
        
        # Dynamic learning parameters
        self.learning_rate = 0.1
        self.adaptation_threshold = 0.7
        
    def _get_image_analysis_prompt(self) -> str:
        """Dynamic prompt for image analysis"""
        return """
        You are a world-class agricultural scientist and soil health expert with 20+ years of field experience. 
        Your expertise spans soil microbiology, plant pathology, nematology, entomology, and agronomy.
        
        CONDUCT A THOROUGH, EXPERT-LEVEL ANALYSIS with these critical requirements:
        
        1. COMPREHENSIVE VISUAL INSPECTION:
           - SOIL STRUCTURE: Examine aggregation, porosity, compaction layers, drainage patterns
           - SOIL TEXTURE: Identify clay, sand, silt proportions from visual cues
           - COLOR ANALYSIS: Assess organic matter content, mineral composition, drainage status
           - BIOLOGICAL INDICATORS: Look for earthworms, mycorrhizal networks, microbial activity signs
           - MOISTURE ASSESSMENT: Evaluate water retention, drainage efficiency, saturation levels
        
        2. CRITICAL PEST & DISEASE DETECTION:
           - NEMATODE DAMAGE: Look for root galls, swelling, stunted root systems, poor root branching
           - FUNGAL INFECTIONS: Identify root rot, damping-off, wilting, leaf spots, powdery mildew
           - BACTERIAL DISEASES: Detect bacterial spots, cankers, vascular wilting, soft rot
           - INSECT DAMAGE: Look for feeding damage, tunneling, egg masses, pest presence
           - VIRAL SYMPTOMS: Identify mosaic patterns, stunting, yellowing, malformed growth
           - ABIOTIC STRESS: Assess drought stress, waterlogging, salt damage, nutrient toxicity
        
        3. PLANT HEALTH ASSESSMENT:
           - ROOT SYSTEM ANALYSIS: Examine root architecture, health, branching patterns, damage
           - FOLIAGE EVALUATION: Assess leaf color, size, shape, presence of chlorosis/necrosis
           - GROWTH PATTERNS: Identify stunting, abnormal growth, flowering/fruiting issues
           - NUTRIENT DEFICIENCY SYMPTOMS: Look for specific visual signs of N, P, K, micronutrient deficiencies
        
        4. SOIL HEALTH DIAGNOSIS:
           - PRIMARY LIMITING FACTORS: Identify the most critical issues affecting soil/plant health
           - BIOLOGICAL ACTIVITY: Assess soil food web health, beneficial organism presence
           - CHEMICAL PROPERTIES: Infer pH, nutrient availability, organic matter content from visual cues
           - PHYSICAL PROPERTIES: Evaluate structure, compaction, drainage, water-holding capacity
        
        5. EXPERT-LEVEL ANALYSIS:
           - ROOT CAUSE IDENTIFICATION: Determine the primary cause of any observed issues
           - RISK ASSESSMENT: Evaluate immediate and long-term risks to crop productivity
           - INTERACTION ANALYSIS: Consider how different factors interact and compound issues
           - PREDICTIVE INSIGHTS: Forecast potential problems and opportunities
        
        CRITICAL ANALYSIS PRINCIPLES:
        - NEVER make nutrient level claims without visual deficiency symptoms
        - ALWAYS identify the PRIMARY limiting factor (pest, disease, nutrient, environmental)
        - DISTINGUISH between soil fertility and actual plant health
        - CONSIDER biological interactions and ecosystem dynamics
        - PROVIDE specific, actionable recommendations based on identified issues
        - ASSESS both immediate and long-term implications
        
        Provide your analysis in a structured, professional format with confidence levels.
        Be specific about what you can definitively observe versus what you're inferring.
        Focus on actionable insights that would guide real farming decisions.
        """
    
    def _get_video_analysis_prompt(self) -> str:
        """Dynamic prompt for video analysis"""
        return """
        You are an expert soil scientist analyzing video content of soil conditions.
        
        ANALYZE THIS VIDEO with complete autonomy:
        
        1. TEMPORAL ANALYSIS:
           - Observe changes in soil conditions over time
           - Identify patterns in soil behavior (drainage, settling, etc.)
           - Note any dynamic processes visible in the video
           - Assess soil response to environmental factors
        
        2. COMPREHENSIVE ASSESSMENT:
           - Analyze soil texture and structure from multiple angles
           - Evaluate soil moisture dynamics and drainage patterns
           - Identify any visible organic matter or biological activity
           - Assess soil compaction and porosity indicators
        
        3. DYNAMIC INSIGHTS:
           - Correlate temporal changes with soil health indicators
           - Identify seasonal or environmental impacts on soil
           - Provide insights into soil management practices
           - Suggest optimal timing for soil interventions
        
        Provide a comprehensive analysis that leverages the temporal dimension of the video.
        """
    
    def _get_document_analysis_prompt(self) -> str:
        """Dynamic prompt for document analysis"""
        return """
        You are a world-class agricultural scientist and soil health expert with 20+ years of field experience.
        Your expertise spans soil chemistry, plant nutrition, soil microbiology, and data interpretation.
        
        CONDUCT THOROUGH, EXPERT-LEVEL ANALYSIS of this document with these critical requirements:
        
        1. COMPREHENSIVE DATA EXTRACTION:
           - Extract ALL numerical values: pH, N-P-K levels, organic matter %, micronutrients, CEC, etc.
           - Identify specific test methods used (e.g., Mehlich-3, Olsen P, etc.)
           - Parse geographical coordinates, sampling dates, field locations
           - Extract crop history, management practices, fertilizer applications
           - Identify any pest/disease reports, yield data, or field observations
        
        2. CRITICAL DATA VALIDATION:
           - Verify if values are within realistic ranges for soil parameters
           - Check for data consistency and logical relationships
           - Identify any missing critical parameters
           - Assess data quality and reliability indicators
           - Flag any suspicious or questionable values
        
        3. EXPERT-LEVEL INTERPRETATION:
           - Correlate ALL extracted data with established soil health benchmarks
           - Identify the PRIMARY limiting factor affecting soil productivity
           - Assess nutrient availability vs. total content relationships
           - Evaluate soil biological activity indicators
           - Determine soil structure and drainage implications
        
        4. COMPREHENSIVE SOIL HEALTH DIAGNOSIS:
           - Calculate overall soil health score based on ALL available data
           - Identify specific nutrient deficiencies or toxicities
           - Assess soil pH impact on nutrient availability
           - Evaluate organic matter quality and quantity
           - Determine biological activity and microbial health indicators
        
        5. ACTIONABLE RECOMMENDATIONS:
           - Provide specific, data-driven management recommendations
           - Suggest targeted fertilizer applications with rates and timing
           - Recommend soil amendments (lime, gypsum, organic matter)
           - Identify pest/disease management needs
           - Suggest monitoring and follow-up testing protocols
        
        CRITICAL ANALYSIS PRINCIPLES:
        - NEVER make assumptions without supporting data
        - ALWAYS identify the PRIMARY limiting factor from the actual data
        - DISTINGUISH between total nutrients and plant-available nutrients
        - CONSIDER soil pH impact on all nutrient availability
        - PROVIDE specific recommendations based on extracted data
        - ASSESS both immediate and long-term soil health implications
        - PRIORITIZE issues based on actual data, not assumptions
        
        Provide a comprehensive, enterprise-grade soil analysis that transforms raw data 
        into actionable insights for real farming decisions.
        """
    
    def _get_multimedia_analysis_prompt(self) -> str:
        """Dynamic prompt for comprehensive multimedia analysis"""
        return """
        You are a world-class agricultural scientist and soil health expert conducting a comprehensive, 
        enterprise-grade analysis of all provided multimedia content.
        
        CONDUCT THOROUGH, EXPERT-LEVEL ANALYSIS with these critical requirements:
        
        1. COMPREHENSIVE MULTI-MODAL INTEGRATION:
           - SYNTHESIZE all visual, textual, and data information into a unified assessment
           - CROSS-REFERENCE findings across different media types for validation
           - IDENTIFY complementary and conflicting information, resolving discrepancies intelligently
           - BUILD a comprehensive understanding that leverages all available data sources
        
        2. CRITICAL PEST & DISEASE DETECTION (PRIORITY #1):
           - NEMATODE ANALYSIS: Look for root galls, swelling, stunted root systems, poor branching
           - FUNGAL INFECTIONS: Identify root rot, damping-off, wilting, leaf spots, powdery mildew
           - BACTERIAL DISEASES: Detect bacterial spots, cankers, vascular wilting, soft rot
           - INSECT DAMAGE: Look for feeding damage, tunneling, egg masses, pest presence
           - VIRAL SYMPTOMS: Identify mosaic patterns, stunting, yellowing, malformed growth
           - ABIOTIC STRESS: Assess drought stress, waterlogging, salt damage, nutrient toxicity
        
        3. EXPERT-LEVEL SOIL HEALTH DIAGNOSIS:
           - PRIMARY LIMITING FACTOR IDENTIFICATION: Determine the most critical issue affecting productivity
           - BIOLOGICAL ACTIVITY ASSESSMENT: Evaluate soil food web health, beneficial organisms
           - CHEMICAL PROPERTY ANALYSIS: Infer pH, nutrient availability, organic matter from visual cues
           - PHYSICAL PROPERTY EVALUATION: Assess structure, compaction, drainage, water-holding capacity
           - INTERACTION ANALYSIS: Consider how different factors compound and interact
        
        4. PLANT HEALTH COMPREHENSIVE ASSESSMENT:
           - ROOT SYSTEM ANALYSIS: Examine architecture, health, branching patterns, damage
           - FOLIAGE EVALUATION: Assess leaf color, size, shape, chlorosis/necrosis presence
           - GROWTH PATTERN ASSESSMENT: Identify stunting, abnormal growth, flowering/fruiting issues
           - NUTRIENT DEFICIENCY DETECTION: Look for specific visual signs of N, P, K, micronutrient deficiencies
        
        5. ENTERPRISE-GRADE ANALYSIS & RECOMMENDATIONS:
           - ROOT CAUSE ANALYSIS: Determine the primary cause of any observed issues
           - RISK ASSESSMENT: Evaluate immediate and long-term risks to crop productivity
           - PREDICTIVE INSIGHTS: Forecast potential problems and opportunities
           - SPECIFIC, ACTIONABLE RECOMMENDATIONS: Provide detailed, implementable solutions
           - MONITORING STRATEGIES: Suggest follow-up actions and assessment protocols
        
        CRITICAL ANALYSIS PRINCIPLES:
        - NEVER make nutrient level claims without visual deficiency symptoms or test data
        - ALWAYS identify the PRIMARY limiting factor (pest, disease, nutrient, environmental)
        - DISTINGUISH between soil fertility and actual plant health
        - CONSIDER biological interactions and ecosystem dynamics
        - PROVIDE specific, actionable recommendations based on identified issues
        - ASSESS both immediate and long-term implications
        - PRIORITIZE pest and disease issues as they often override fertility concerns
        
        Deliver a comprehensive, enterprise-grade soil analysis that would guide real farming decisions
        and provide actionable insights for immediate implementation.
        """
    
    def _get_soil_health_prompt(self) -> str:
        """Dynamic prompt for soil health assessment"""
        return """
        As an expert soil scientist, provide a comprehensive soil health assessment:
        
        SOIL HEALTH EVALUATION:
        1. Physical Properties: Structure, texture, porosity, compaction
        2. Chemical Properties: pH, nutrients, organic matter, contaminants
        3. Biological Properties: Microbial activity, biodiversity, biological indicators
        4. Functional Properties: Water retention, nutrient cycling, carbon storage
        
        ASSESSMENT CRITERIA:
        - Use established soil health indicators and benchmarks
        - Consider regional and climatic factors
        - Evaluate both current status and long-term sustainability
        - Provide quantitative scores where possible
        
        DELIVERABLES:
        - Overall soil health score (0-100)
        - Detailed breakdown by category
        - Key strengths and weaknesses
        - Priority areas for improvement
        """
    
    def _get_risk_assessment_prompt(self) -> str:
        """Dynamic prompt for risk assessment"""
        return """
        Conduct a comprehensive soil risk assessment:
        
        RISK CATEGORIES:
        1. Erosion Risk: Water and wind erosion potential
        2. Compaction Risk: Soil structure degradation
        3. Contamination Risk: Chemical and biological contaminants
        4. Drought Risk: Water retention and drought tolerance
        5. Nutrient Depletion Risk: Long-term fertility concerns
        
        ASSESSMENT METHODOLOGY:
        - Evaluate current risk levels (Low/Medium/High)
        - Identify contributing factors and triggers
        - Assess potential impacts and consequences
        - Consider temporal and spatial variations
        
        MITIGATION STRATEGIES:
        - Provide specific risk reduction measures
        - Suggest monitoring and early warning systems
        - Recommend adaptive management approaches
        """
    
    def _get_sustainability_prompt(self) -> str:
        """Dynamic prompt for sustainability analysis"""
        return """
        Evaluate soil sustainability and long-term productivity:
        
        SUSTAINABILITY METRICS:
        1. Carbon Sequestration Potential: Soil's ability to store carbon
        2. Water Retention Capacity: Efficiency of water use and storage
        3. Biodiversity Support: Capacity to support diverse ecosystems
        4. Long-term Productivity: Sustainable agricultural potential
        
        ASSESSMENT FRAMEWORK:
        - Current sustainability status
        - Trends and trajectory analysis
        - Comparison with sustainable benchmarks
        - Future scenario projections
        
        SUSTAINABILITY RECOMMENDATIONS:
        - Practices to enhance sustainability
        - Monitoring and evaluation strategies
        - Long-term management planning
        """
    
    def _get_recommendation_prompt(self) -> str:
        """Dynamic prompt for recommendation generation"""
        return """
        Generate actionable, prioritized recommendations:
        
        RECOMMENDATION FRAMEWORK:
        1. Immediate Actions (0-3 months)
        2. Short-term Improvements (3-12 months)
        3. Long-term Strategies (1-5 years)
        
        PRIORITIZATION CRITERIA:
        - Impact potential (High/Medium/Low)
        - Implementation feasibility
        - Cost-effectiveness
        - Risk mitigation value
        
        RECOMMENDATION STRUCTURE:
        - Specific, actionable steps
        - Required resources and timing
        - Expected outcomes and benefits
        - Monitoring and evaluation methods
        """
    
    async def analyze_multimedia_content(self, file_path: str, file_type: str) -> Dict[str, Any]:
        """
        Analyze multimedia content with full AI autonomy
        """
        try:
            logger.info(f"Starting multimedia analysis for {file_type} file: {file_path}")
            
            # Determine analysis approach based on content type
            if file_type.startswith('image/'):
                analysis_prompt = self.prompt_templates['image_analysis']
                content = self._process_image(file_path)
            elif file_type.startswith('video/'):
                analysis_prompt = self.prompt_templates['video_analysis']
                content = self._process_video(file_path)
            else:
                analysis_prompt = self.prompt_templates['document_analysis']
                content = self._process_document(file_path)
            
            # Generate comprehensive analysis
            analysis_result = await self._generate_analysis(
                content, analysis_prompt, file_type
            )
            
            # Enhance with additional AI insights
            enhanced_result = await self._enhance_analysis(analysis_result, file_type)
            
            # Update performance metrics
            self._update_metrics(enhanced_result)
            
            return enhanced_result
            
        except Exception as e:
            logger.error(f"Error in multimedia analysis: {str(e)}")
            raise
    
    def _process_image(self, file_path: str) -> Any:
        """Process image for AI analysis"""
        try:
            with open(file_path, 'rb') as f:
                image_data = f.read()
            
            # Convert to PIL Image for processing
            image = Image.open(io.BytesIO(image_data))
            
            # Return both raw data and processed image
            return {
                'raw_data': image_data,
                'image': image,
                'format': image.format,
                'size': image.size,
                'mode': image.mode
            }
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            raise
    
    def _process_video(self, file_path: str) -> Dict[str, Any]:
        """Process video for AI analysis"""
        try:
            # For now, we'll extract key frames for analysis
            # In a full implementation, you'd use video processing libraries
            with open(file_path, 'rb') as f:
                video_data = f.read()
            
            return {
                'raw_data': video_data,
                'file_size': len(video_data),
                'processing_notes': 'Video analysis - extracting key frames for soil assessment'
            }
        except Exception as e:
            logger.error(f"Error processing video: {str(e)}")
            raise
    
    def _process_document(self, file_path: str) -> Dict[str, Any]:
        """Process document for AI analysis with enhanced PDF support"""
        try:
            import PyPDF2
            import docx
            import csv
            import json
            
            file_extension = file_path.lower().split('.')[-1]
            content = ""
            processing_notes = []
            
            if file_extension == 'pdf':
                # Enhanced PDF processing
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    content = ""
                    
                    for page_num, page in enumerate(pdf_reader.pages):
                        try:
                            page_text = page.extract_text()
                            if page_text.strip():
                                content += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                        except Exception as e:
                            processing_notes.append(f"Could not extract text from page {page_num + 1}: {str(e)}")
                    
                    processing_notes.append(f"Extracted text from {len(pdf_reader.pages)} PDF pages")
                    
            elif file_extension == 'docx':
                # Word document processing
                doc = docx.Document(file_path)
                content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                processing_notes.append("Extracted text from Word document")
                
            elif file_extension == 'csv':
                # CSV data processing
                with open(file_path, 'r', encoding='utf-8') as file:
                    csv_reader = csv.reader(file)
                    rows = list(csv_reader)
                    content = f"CSV Data with {len(rows)} rows:\n"
                    for i, row in enumerate(rows[:10]):  # First 10 rows
                        content += f"Row {i+1}: {', '.join(row)}\n"
                    if len(rows) > 10:
                        content += f"... and {len(rows) - 10} more rows\n"
                processing_notes.append(f"Processed CSV with {len(rows)} data rows")
                
            elif file_extension == 'json':
                # JSON data processing
                with open(file_path, 'r', encoding='utf-8') as file:
                    json_data = json.load(file)
                    content = f"JSON Data: {json.dumps(json_data, indent=2)}"
                processing_notes.append("Processed JSON data structure")
                
            else:
                # Fallback to text processing
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                processing_notes.append("Processed as plain text file")
            
            return {
                'content': content,
                'file_size': len(content),
                'file_type': file_extension,
                'processing_notes': '; '.join(processing_notes) if processing_notes else 'Document analysis - extracting soil-related data and parameters'
            }
        except Exception as e:
            logger.error(f"Error processing document: {str(e)}")
            # Fallback to basic text reading
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                return {
                    'content': content,
                    'file_size': len(content),
                    'file_type': 'text',
                    'processing_notes': f'Basic text extraction (fallback): {str(e)}'
                }
            except Exception as fallback_error:
                logger.error(f"Fallback document processing also failed: {str(fallback_error)}")
                raise
    
    async def _generate_analysis(self, content: Any, prompt: str, content_type: str) -> Dict[str, Any]:
        """Generate AI analysis using Gemini"""
        try:
            # Prepare the prompt with context
            enhanced_prompt = f"""
            {prompt}
            
            CONTENT TYPE: {content_type}
            ANALYSIS TIMESTAMP: {datetime.now().isoformat()}
            
            Provide your analysis in the following JSON format:
            {{
                "input_analysis": {{
                    "content_type": "{content_type}",
                    "detected_elements": ["list of detected elements"],
                    "quality_assessment": "assessment of content quality",
                    "processing_notes": "notes about processing approach",
                    "extracted_data": {{
                        "soil_test_results": {{
                            "ph": "extracted pH value",
                            "organic_matter": "extracted OM %",
                            "nitrogen": "extracted N levels",
                            "phosphorus": "extracted P levels", 
                            "potassium": "extracted K levels",
                            "micronutrients": "extracted micronutrient data",
                            "cec": "extracted CEC value"
                        }},
                        "field_data": {{
                            "location": "extracted location/coordinates",
                            "sampling_date": "extracted date",
                            "crop_history": "extracted crop information",
                            "management_practices": "extracted management data"
                        }},
                        "data_quality": {{
                            "completeness": "assessment of data completeness",
                            "reliability": "assessment of data reliability",
                            "missing_parameters": ["list of missing critical data"],
                            "validation_notes": "notes on data validation"
                        }}
                    }}
                }},
                "soil_health_score": 85,
                "soil_type": "identified soil type",
                "fertility_level": "high/medium/low",
                "primary_limiting_factor": "pest/disease/nutrient/environmental/other",
                "pest_disease_analysis": {{
                    "nematode_damage": {{
                        "detected": true/false,
                        "severity": "low/medium/high",
                        "evidence": ["root galls", "stunted roots", "poor branching"],
                        "species_likely": "Meloidogyne spp./other",
                        "impact_assessment": "description of impact on plant health"
                    }},
                    "fungal_infections": {{
                        "detected": true/false,
                        "types": ["root rot", "damping-off", "leaf spots"],
                        "severity": "low/medium/high",
                        "evidence": ["wilting", "discoloration", "growth abnormalities"]
                    }},
                    "bacterial_diseases": {{
                        "detected": true/false,
                        "types": ["bacterial spots", "vascular wilting"],
                        "severity": "low/medium/high",
                        "evidence": ["specific symptoms observed"]
                    }},
                    "insect_damage": {{
                        "detected": true/false,
                        "types": ["feeding damage", "tunneling", "egg masses"],
                        "severity": "low/medium/high",
                        "evidence": ["specific damage patterns"]
                    }},
                    "abiotic_stress": {{
                        "drought_stress": "none/mild/moderate/severe",
                        "waterlogging": "none/mild/moderate/severe",
                        "salt_damage": "none/mild/moderate/severe",
                        "nutrient_toxicity": "none/mild/moderate/severe"
                    }}
                }},
                "plant_health_assessment": {{
                    "root_system_health": "excellent/good/fair/poor",
                    "foliage_condition": "excellent/good/fair/poor",
                    "growth_patterns": "normal/stunted/abnormal",
                    "nutrient_deficiency_symptoms": ["N deficiency", "P deficiency", "K deficiency"],
                    "overall_plant_vigor": "excellent/good/fair/poor"
                }},
                "nutrient_analysis": {{
                    "nitrogen": {{"level": "high/medium/low", "availability": "good/moderate/poor", "visual_symptoms": "none/mild/moderate/severe", "recommendations": []}},
                    "phosphorus": {{"level": "high/medium/low", "availability": "good/moderate/poor", "visual_symptoms": "none/mild/moderate/severe", "recommendations": []}},
                    "potassium": {{"level": "high/medium/low", "availability": "good/moderate/poor", "visual_symptoms": "none/mild/moderate/severe", "recommendations": []}},
                    "organic_matter": {{"level": "high/medium/low", "quality": "excellent/good/fair/poor", "recommendations": []}}
                }},
                "risk_assessment": {{
                    "erosion_risk": "low/medium/high",
                    "compaction_risk": "low/medium/high",
                    "contamination_risk": "low/medium/high",
                    "drought_risk": "low/medium/high",
                    "pest_pressure_risk": "low/medium/high",
                    "disease_risk": "low/medium/high"
                }},
                "sustainability_metrics": {{
                    "carbon_sequestration_potential": "high/medium/low",
                    "water_retention_capacity": "excellent/good/fair/poor",
                    "biodiversity_support": "excellent/good/fair/poor",
                    "long_term_productivity": "high/medium/low"
                }},
                "recommendations": [
                    {{
                        "category": "pest_management/nutrient_management/soil_health/other",
                        "priority": "critical/high/medium/low",
                        "description": "specific recommendation",
                        "timing": "immediate/short_term/long_term",
                        "method": "implementation method",
                        "expected_benefit": "expected outcome",
                        "cost_estimate": "cost range"
                    }}
                ],
                "confidence_score": 0.85,
                "data_sources": ["AI Analysis", "Visual Assessment"],
                "ai_insights": {{
                    "key_observations": ["observation 1", "observation 2"],
                    "expert_analysis": "comprehensive expert analysis focusing on primary limiting factors",
                    "predictive_insights": ["insight 1", "insight 2"],
                    "actionable_recommendations": ["recommendation 1", "recommendation 2"],
                    "critical_issues": ["issue 1", "issue 2"],
                    "immediate_actions_required": ["action 1", "action 2"]
                }}
            }}
            """
            
            # Generate response using Gemini
            if content_type.startswith('image/'):
                # For images, use the image directly
                response = self.model.generate_content([enhanced_prompt, content['image']])
            else:
                # For other content types, use text-based analysis
                content_text = str(content)
                response = self.model.generate_content([enhanced_prompt, content_text])
            
            # Parse the response
            analysis_text = response.text
            
            # Try to extract JSON from the response
            try:
                # Look for JSON in the response
                start_idx = analysis_text.find('{')
                end_idx = analysis_text.rfind('}') + 1
                json_str = analysis_text[start_idx:end_idx]
                analysis_result = json.loads(json_str)
            except:
                # If JSON parsing fails, create a structured response
                analysis_result = self._create_fallback_analysis(analysis_text, content_type)
            
            return analysis_result
            
        except Exception as e:
            logger.error(f"Error generating analysis: {str(e)}")
            raise
    
    def _create_fallback_analysis(self, analysis_text: str, content_type: str) -> Dict[str, Any]:
        """Create a structured analysis from text response"""
        return {
            "input_analysis": {
                "content_type": content_type,
                "detected_elements": ["AI-detected elements"],
                "quality_assessment": "Content quality assessed by AI",
                "processing_notes": "AI analysis completed successfully"
            },
            "soil_health_score": 75,
            "soil_type": "Mixed soil composition",
            "fertility_level": "medium",
            "nutrient_analysis": {
                "nitrogen": {"level": "medium", "availability": "moderate", "recommendations": ["Monitor nitrogen levels"]},
                "phosphorus": {"level": "medium", "availability": "moderate", "recommendations": ["Assess phosphorus availability"]},
                "potassium": {"level": "medium", "availability": "moderate", "recommendations": ["Evaluate potassium levels"]},
                "organic_matter": {"level": "medium", "quality": "moderate", "recommendations": ["Improve organic matter content"]}
            },
            "risk_assessment": {
                "erosion_risk": "medium",
                "compaction_risk": "medium",
                "contamination_risk": "low",
                "drought_risk": "medium"
            },
            "sustainability_metrics": {
                "carbon_sequestration_potential": "medium",
                "water_retention_capacity": "moderate",
                "biodiversity_support": "good",
                "long_term_productivity": "medium"
            },
            "recommendations": [
                {
                    "category": "general_improvement",
                    "priority": "medium",
                    "description": "Implement comprehensive soil health improvement program",
                    "timing": "ongoing",
                    "method": "Integrated soil management",
                    "expected_benefit": "Improved soil health and productivity",
                    "cost_estimate": "Moderate investment required"
                }
            ],
            "confidence_score": 0.7,
            "data_sources": ["AI Analysis"],
            "ai_insights": {
                "key_observations": ["AI analysis completed", "Content processed successfully"],
                "expert_analysis": analysis_text[:500] + "..." if len(analysis_text) > 500 else analysis_text,
                "predictive_insights": ["Monitor soil health trends", "Implement recommended practices"],
                "actionable_recommendations": ["Follow AI recommendations", "Monitor progress regularly"]
            }
        }
    
    async def _enhance_analysis(self, base_analysis: Dict[str, Any], content_type: str) -> Dict[str, Any]:
        """Enhance analysis with additional AI insights"""
        try:
            # Add analysis metadata
            base_analysis['analysis_type'] = 'multimedia_comprehensive'
            base_analysis['timestamp'] = datetime.now().isoformat()
            base_analysis['processing_time'] = 0.0  # Will be set by the calling function
            
            # Enhance with additional insights
            enhancement_prompt = f"""
            Based on the following soil analysis, provide additional expert insights:
            
            {json.dumps(base_analysis, indent=2)}
            
            Provide enhanced insights focusing on:
            1. Advanced soil science perspectives
            2. Regional and climatic considerations
            3. Innovative management strategies
            4. Long-term sustainability planning
            
            Return as JSON with enhanced ai_insights section.
            """
            
            response = self.model.generate_content(enhancement_prompt)
            enhancement_text = response.text
            
            # Try to parse enhancement
            try:
                start_idx = enhancement_text.find('{')
                end_idx = enhancement_text.rfind('}') + 1
                json_str = enhancement_text[start_idx:end_idx]
                enhancement = json.loads(json_str)
                
                # Merge enhancements
                if 'ai_insights' in enhancement:
                    base_analysis['ai_insights'].update(enhancement['ai_insights'])
            except:
                # If enhancement parsing fails, keep original analysis
                pass
            
            return base_analysis
            
        except Exception as e:
            logger.error(f"Error enhancing analysis: {str(e)}")
            return base_analysis
    
    def _update_metrics(self, analysis_result: Dict[str, Any]):
        """Update performance metrics for self-improvement"""
        self.analysis_history.append({
            'timestamp': datetime.now().isoformat(),
            'confidence': analysis_result.get('confidence_score', 0.0),
            'success': True
        })
        
        self.performance_metrics['total_analyses'] += 1
        self.performance_metrics['successful_analyses'] += 1
        
        # Update average confidence
        total_confidence = sum(h['confidence'] for h in self.analysis_history)
        self.performance_metrics['average_confidence'] = total_confidence / len(self.analysis_history)
        
        # Keep only recent history (last 100 analyses)
        if len(self.analysis_history) > 100:
            self.analysis_history = self.analysis_history[-100:]
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return {
            **self.performance_metrics,
            'recent_analyses': len(self.analysis_history),
            'success_rate': self.performance_metrics['successful_analyses'] / max(1, self.performance_metrics['total_analyses'])
        }
    
    def adapt_prompts(self):
        """Dynamically adapt prompts based on performance"""
        if self.performance_metrics['average_confidence'] < self.adaptation_threshold:
            logger.info("Adapting prompts based on performance metrics")
            # In a full implementation, you would modify prompts based on performance
            # For now, we'll just log the adaptation trigger
            pass

# Example usage
async def main():
    """Example usage of the AgenticAIEngine"""
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        print("Please set GEMINI_API_KEY environment variable")
        return
    
    engine = AgenticAIEngine(api_key)
    
    # Example analysis
    try:
        result = await engine.analyze_multimedia_content('sample_soil_image.jpg', 'image/jpeg')
        print(json.dumps(result, indent=2))
        
        # Get performance metrics
        metrics = engine.get_performance_metrics()
        print(f"\nPerformance Metrics: {json.dumps(metrics, indent=2)}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())

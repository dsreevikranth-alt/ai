"""
Advanced Prompt Engineering System for Soil Analysis
===================================================

This module provides sophisticated prompt engineering capabilities for the soil analysis AI system.
It includes dynamic prompt generation, context-aware prompting, and multi-step reasoning prompts.

Author: Enterprise AI Solutions
Version: 2.0
"""

import json
import logging
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class PromptType(Enum):
    """Types of prompts for different analysis stages"""
    SOIL_ANALYSIS = "soil_analysis"
    NUTRIENT_ASSESSMENT = "nutrient_assessment"
    RISK_EVALUATION = "risk_evaluation"
    RECOMMENDATIONS = "recommendations"
    SUSTAINABILITY = "sustainability"
    COMPREHENSIVE_REPORT = "comprehensive_report"

@dataclass
class PromptContext:
    """Context information for prompt generation"""
    location: Dict[str, float]
    soil_data: Dict[str, Any]
    climate_data: Dict[str, Any]
    analysis_depth: int
    analysis_type: str
    timestamp: str
    user_requirements: List[str]
    previous_analysis: Optional[Dict[str, Any]] = None

class AdvancedPromptEngine:
    """Advanced prompt engineering system for soil analysis"""
    
    def __init__(self):
        self.prompt_templates = self._initialize_prompt_templates()
        self.context_enhancers = self._initialize_context_enhancers()
        self.reasoning_chains = self._initialize_reasoning_chains()
    
    def _initialize_prompt_templates(self) -> Dict[PromptType, str]:
        """Initialize prompt templates for different analysis types"""
        return {
            PromptType.SOIL_ANALYSIS: self._get_soil_analysis_template(),
            PromptType.NUTRIENT_ASSESSMENT: self._get_nutrient_assessment_template(),
            PromptType.RISK_EVALUATION: self._get_risk_evaluation_template(),
            PromptType.RECOMMENDATIONS: self._get_recommendations_template(),
            PromptType.SUSTAINABILITY: self._get_sustainability_template(),
            PromptType.COMPREHENSIVE_REPORT: self._get_comprehensive_report_template()
        }
    
    def _initialize_context_enhancers(self) -> Dict[str, str]:
        """Initialize context enhancement strategies"""
        return {
            "scientific_principles": self._get_scientific_principles_context(),
            "regional_considerations": self._get_regional_considerations_context(),
            "seasonal_factors": self._get_seasonal_factors_context(),
            "crop_specific": self._get_crop_specific_context(),
            "sustainability_framework": self._get_sustainability_framework_context()
        }
    
    def _initialize_reasoning_chains(self) -> Dict[str, List[str]]:
        """Initialize multi-step reasoning chains"""
        return {
            "soil_health_assessment": [
                "Analyze physical properties",
                "Evaluate chemical composition",
                "Assess biological indicators",
                "Consider environmental factors",
                "Calculate composite health score"
            ],
            "nutrient_analysis": [
                "Measure nutrient levels",
                "Assess nutrient availability",
                "Evaluate nutrient balance",
                "Consider plant requirements",
                "Identify deficiencies/excesses"
            ],
            "risk_assessment": [
                "Identify potential risks",
                "Evaluate risk probability",
                "Assess risk severity",
                "Consider mitigation strategies",
                "Calculate overall risk score"
            ]
        }
    
    def generate_prompt(self, prompt_type: PromptType, context: PromptContext) -> str:
        """Generate a sophisticated prompt for the given type and context"""
        try:
            # Get base template
            template = self.prompt_templates[prompt_type]
            
            # Enhance with context
            enhanced_context = self._enhance_context(context)
            
            # Apply reasoning chain if applicable
            reasoning_chain = self._get_reasoning_chain(prompt_type)
            
            # Generate final prompt
            prompt = self._assemble_prompt(template, enhanced_context, reasoning_chain)
            
            logger.info(f"Generated {prompt_type.value} prompt with {len(prompt)} characters")
            return prompt
            
        except Exception as e:
            logger.error(f"Error generating prompt: {e}")
            raise
    
    def _enhance_context(self, context: PromptContext) -> Dict[str, Any]:
        """Enhance context with additional scientific and regional information"""
        enhanced = {
            "base_context": context,
            "scientific_principles": self.context_enhancers["scientific_principles"],
            "regional_considerations": self._get_regional_context(context.location),
            "seasonal_factors": self._get_seasonal_context(context.timestamp),
            "analysis_framework": self._get_analysis_framework(context.analysis_type)
        }
        
        return enhanced
    
    def _get_reasoning_chain(self, prompt_type: PromptType) -> Optional[List[str]]:
        """Get reasoning chain for the prompt type"""
        chain_mapping = {
            PromptType.SOIL_ANALYSIS: "soil_health_assessment",
            PromptType.NUTRIENT_ASSESSMENT: "nutrient_analysis",
            PromptType.RISK_EVALUATION: "risk_assessment"
        }
        
        chain_name = chain_mapping.get(prompt_type)
        return self.reasoning_chains.get(chain_name) if chain_name else None
    
    def _assemble_prompt(self, template: str, enhanced_context: Dict[str, Any], reasoning_chain: Optional[List[str]]) -> str:
        """Assemble the final prompt with all components"""
        prompt_parts = [
            self._get_system_identity(),
            self._get_analysis_instructions(),
            template,
            self._get_context_section(enhanced_context),
            self._get_reasoning_section(reasoning_chain) if reasoning_chain else "",
            self._get_output_format_section(),
            self._get_quality_assurance_section()
        ]
        
        return "\n\n".join(filter(None, prompt_parts))
    
    def _get_system_identity(self) -> str:
        """Get system identity and role definition"""
        return """
You are an advanced AI soil scientist with expertise in:
- Soil chemistry, physics, and biology
- Agricultural systems and crop nutrition
- Environmental sustainability and conservation
- Precision agriculture and data analysis
- International soil classification systems
- Climate-soil interactions and modeling

You have access to the latest scientific research, soil databases, and agricultural best practices.
Your analysis is based on scientific principles, empirical data, and evidence-based recommendations.
"""
    
    def _get_analysis_instructions(self) -> str:
        """Get general analysis instructions"""
        return """
ANALYSIS INSTRUCTIONS:
1. Use only the provided data - no assumptions or hardcoded values
2. Apply scientific principles and current research findings
3. Consider regional, seasonal, and environmental factors
4. Provide quantitative assessments where possible
5. Include confidence levels for all assessments
6. Base recommendations on evidence and best practices
7. Consider sustainability and long-term soil health
8. Provide actionable, implementable recommendations
"""
    
    def _get_soil_analysis_template(self) -> str:
        """Template for comprehensive soil analysis"""
        return """
COMPREHENSIVE SOIL ANALYSIS TASK:

You are analyzing soil at the specified location using the provided data. Your analysis should include:

1. SOIL CLASSIFICATION:
   - Determine soil type using international classification systems
   - Assess soil texture and structure
   - Evaluate soil formation factors

2. PHYSICAL PROPERTIES:
   - Analyze soil structure and porosity
   - Assess water-holding capacity
   - Evaluate drainage characteristics
   - Determine compaction risk

3. CHEMICAL PROPERTIES:
   - Analyze pH and its implications
   - Assess nutrient levels and availability
   - Evaluate cation exchange capacity
   - Determine salinity and alkalinity

4. BIOLOGICAL INDICATORS:
   - Assess organic matter content and quality
   - Evaluate biological activity potential
   - Consider carbon sequestration capacity

5. ENVIRONMENTAL FACTORS:
   - Consider climate-soil interactions
   - Assess erosion potential
   - Evaluate contamination risks
   - Consider sustainability metrics
"""
    
    def _get_nutrient_assessment_template(self) -> str:
        """Template for nutrient assessment"""
        return """
NUTRIENT ASSESSMENT TASK:

Analyze the nutrient status of the soil considering:

1. MACRONUTRIENTS:
   - Nitrogen (N): availability, forms, cycling
   - Phosphorus (P): levels, availability, fixation
   - Potassium (K): content, exchangeable forms
   - Calcium (Ca): levels, pH effects
   - Magnesium (Mg): content, balance with Ca
   - Sulfur (S): availability, organic forms

2. MICRONUTRIENTS:
   - Iron (Fe), Manganese (Mn), Zinc (Zn)
   - Copper (Cu), Boron (B), Molybdenum (Mo)
   - Chlorine (Cl), Nickel (Ni)

3. NUTRIENT INTERACTIONS:
   - Antagonistic and synergistic effects
   - pH influence on availability
   - Organic matter effects
   - Microbial interactions

4. PLANT REQUIREMENTS:
   - Crop-specific nutrient needs
   - Growth stage requirements
   - Deficiency symptoms
   - Toxicity thresholds
"""
    
    def _get_risk_evaluation_template(self) -> str:
        """Template for risk evaluation"""
        return """
RISK EVALUATION TASK:

Assess potential risks to soil health and productivity:

1. EROSION RISKS:
   - Water erosion potential
   - Wind erosion susceptibility
   - Slope and cover factors
   - Conservation measures needed

2. COMPACTION RISKS:
   - Machinery traffic impact
   - Livestock trampling
   - Tillage effects
   - Prevention strategies

3. CONTAMINATION RISKS:
   - Heavy metal accumulation
   - Pesticide residues
   - Industrial pollutants
   - Remediation needs

4. CLIMATE RISKS:
   - Drought susceptibility
   - Flooding potential
   - Temperature stress
   - Adaptation strategies

5. BIOLOGICAL RISKS:
   - Pathogen presence
   - Pest pressure
   - Invasive species
   - Disease management
"""
    
    def _get_recommendations_template(self) -> str:
        """Template for recommendations generation"""
        return """
RECOMMENDATIONS GENERATION TASK:

Provide specific, actionable recommendations for soil improvement:

1. NUTRIENT MANAGEMENT:
   - Fertilizer recommendations
   - Organic matter additions
   - pH adjustment needs
   - Application timing and methods

2. SOIL STRUCTURE IMPROVEMENT:
   - Tillage recommendations
   - Cover cropping strategies
   - Organic amendments
   - Compaction alleviation

3. WATER MANAGEMENT:
   - Irrigation strategies
   - Drainage improvements
   - Water conservation
   - Erosion control

4. SUSTAINABLE PRACTICES:
   - Conservation tillage
   - Crop rotation planning
   - Integrated pest management
   - Carbon sequestration strategies

5. MONITORING AND EVALUATION:
   - Soil testing schedule
   - Performance indicators
   - Adjustment protocols
   - Long-term planning
"""
    
    def _get_sustainability_template(self) -> str:
        """Template for sustainability assessment"""
        return """
SUSTAINABILITY ASSESSMENT TASK:

Evaluate the sustainability of current soil management practices:

1. ENVIRONMENTAL SUSTAINABILITY:
   - Carbon footprint
   - Water use efficiency
   - Biodiversity support
   - Pollution prevention

2. ECONOMIC SUSTAINABILITY:
   - Cost-effectiveness
   - Profitability potential
   - Resource efficiency
   - Market opportunities

3. SOCIAL SUSTAINABILITY:
   - Community impact
   - Food security contribution
   - Knowledge sharing
   - Stakeholder engagement

4. LONG-TERM VIABILITY:
   - Soil health trajectory
   - Climate resilience
   - Adaptation capacity
   - Future productivity
"""
    
    def _get_comprehensive_report_template(self) -> str:
        """Template for comprehensive report generation"""
        return """
COMPREHENSIVE REPORT GENERATION TASK:

Create a professional, comprehensive soil analysis report:

1. EXECUTIVE SUMMARY:
   - Key findings overview
   - Critical issues identified
   - Priority recommendations
   - Expected outcomes

2. TECHNICAL ANALYSIS:
   - Detailed soil characterization
   - Scientific explanations
   - Data interpretation
   - Confidence assessments

3. RECOMMENDATIONS:
   - Prioritized action items
   - Implementation timeline
   - Resource requirements
   - Success metrics

4. RISK ASSESSMENT:
   - Identified risks
   - Mitigation strategies
   - Monitoring protocols
   - Contingency plans

5. SUSTAINABILITY EVALUATION:
   - Current status
   - Improvement potential
   - Long-term outlook
   - Best practices
"""
    
    def _get_scientific_principles_context(self) -> str:
        """Get scientific principles context"""
        return """
SCIENTIFIC PRINCIPLES APPLIED:
- Soil formation processes and factors
- Nutrient cycling and availability
- Soil-water-plant relationships
- Microbial ecology and function
- Carbon and nitrogen cycles
- pH and nutrient interactions
- Soil structure and function
- Erosion and conservation principles
"""
    
    def _get_regional_considerations_context(self) -> str:
        """Get regional considerations context"""
        return """
REGIONAL CONSIDERATIONS:
- Climate zone characteristics
- Soil formation history
- Agricultural practices
- Local regulations
- Market conditions
- Cultural factors
- Infrastructure availability
"""
    
    def _get_seasonal_factors_context(self) -> str:
        """Get seasonal factors context"""
        return """
SEASONAL FACTORS:
- Growing season characteristics
- Temperature patterns
- Precipitation distribution
- Crop rotation timing
- Management windows
- Risk periods
"""
    
    def _get_crop_specific_context(self) -> str:
        """Get crop-specific context"""
        return """
CROP-SPECIFIC CONSIDERATIONS:
- Nutrient requirements
- Growth characteristics
- Root system development
- Water needs
- Disease susceptibility
- Market value
"""
    
    def _get_sustainability_framework_context(self) -> str:
        """Get sustainability framework context"""
        return """
SUSTAINABILITY FRAMEWORK:
- Environmental impact assessment
- Economic viability analysis
- Social responsibility factors
- Long-term resource management
- Climate change adaptation
- Biodiversity conservation
"""
    
    def _get_regional_context(self, location: Dict[str, float]) -> str:
        """Get region-specific context based on location"""
        lat, lon = location.get("latitude", 0), location.get("longitude", 0)
        
        # This would typically use a geocoding service or database
        # For now, provide general regional considerations
        return f"""
REGIONAL CONTEXT (Lat: {lat}, Lon: {lon}):
- Climate zone analysis
- Soil formation factors
- Agricultural practices
- Local regulations
- Market conditions
"""
    
    def _get_seasonal_context(self, timestamp: str) -> str:
        """Get seasonal context based on timestamp"""
        try:
            dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            season = self._determine_season(dt.month)
            
            return f"""
SEASONAL CONTEXT ({season}):
- Current season characteristics
- Temperature patterns
- Precipitation expectations
- Management timing
- Risk factors
"""
        except:
            return "SEASONAL CONTEXT: Unable to determine season from timestamp"
    
    def _determine_season(self, month: int) -> str:
        """Determine season from month"""
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Fall"
    
    def _get_analysis_framework(self, analysis_type: str) -> str:
        """Get analysis framework based on type"""
        frameworks = {
            "comprehensive": "Comprehensive multi-factor analysis",
            "nutrient": "Nutrient-focused analysis",
            "sustainability": "Sustainability-focused analysis",
            "risk": "Risk assessment focused analysis"
        }
        
        return f"ANALYSIS FRAMEWORK: {frameworks.get(analysis_type, 'Standard analysis')}"
    
    def _get_context_section(self, enhanced_context: Dict[str, Any]) -> str:
        """Get context section for the prompt"""
        context = enhanced_context["base_context"]
        
        return f"""
ANALYSIS CONTEXT:
Location: {context.location}
Analysis Depth: {context.analysis_depth} cm
Analysis Type: {context.analysis_type}
Timestamp: {context.timestamp}

SOIL DATA:
{json.dumps(context.soil_data, indent=2)}

CLIMATE DATA:
{json.dumps(context.climate_data, indent=2)}

{enhanced_context["scientific_principles"]}
{enhanced_context["regional_considerations"]}
{enhanced_context["seasonal_factors"]}
{enhanced_context["analysis_framework"]}
"""
    
    def _get_reasoning_section(self, reasoning_chain: List[str]) -> str:
        """Get reasoning section for multi-step analysis"""
        steps = "\n".join([f"{i+1}. {step}" for i, step in enumerate(reasoning_chain)])
        
        return f"""
ANALYSIS REASONING CHAIN:
Follow this step-by-step approach:
{steps}

For each step, provide:
- Analysis methodology
- Key findings
- Confidence level
- Supporting evidence
"""
    
    def _get_output_format_section(self) -> str:
        """Get output format section"""
        return """
OUTPUT FORMAT REQUIREMENTS:
1. Provide only valid JSON output
2. Include all required fields
3. Use appropriate data types
4. Include confidence scores
5. Provide detailed explanations
6. Include data sources
7. Add timestamps and metadata

QUALITY STANDARDS:
- Scientific accuracy
- Practical applicability
- Clear communication
- Evidence-based conclusions
- Actionable recommendations
"""
    
    def _get_quality_assurance_section(self) -> str:
        """Get quality assurance section"""
        return """
QUALITY ASSURANCE CHECKLIST:
✓ All data sources verified
✓ Scientific principles applied
✓ Regional factors considered
✓ Seasonal factors included
✓ Confidence levels provided
✓ Recommendations are actionable
✓ Risk factors identified
✓ Sustainability considered
✓ Output format validated
✓ No hardcoded assumptions used
"""

# Example usage
def create_sample_context() -> PromptContext:
    """Create a sample context for testing"""
    return PromptContext(
        location={"latitude": 28.6139, "longitude": 77.2090},
        soil_data={
            "ph": 7.2,
            "organic_carbon": 1.5,
            "nitrogen": 0.12,
            "phosphorus": 0.08,
            "potassium": 0.15
        },
        climate_data={
            "temperature_avg": 25.0,
            "precipitation_annual": 800.0,
            "humidity_avg": 65.0
        },
        analysis_depth=30,
        analysis_type="comprehensive",
        timestamp=datetime.now(timezone.utc).isoformat(),
        user_requirements=["crop_production", "sustainability", "cost_effectiveness"]
    )

if __name__ == "__main__":
    # Test the prompt engine
    engine = AdvancedPromptEngine()
    context = create_sample_context()
    
    # Generate different types of prompts
    for prompt_type in PromptType:
        try:
            prompt = engine.generate_prompt(prompt_type, context)
            print(f"\n=== {prompt_type.value.upper()} PROMPT ===")
            print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
        except Exception as e:
            print(f"Error generating {prompt_type.value} prompt: {e}")

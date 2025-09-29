"""
Real-Time Data Processing Pipeline for Soil Analysis
===================================================

This module provides comprehensive data fetching, processing, and validation capabilities
for the soil analysis AI system. It integrates multiple data sources and ensures data quality.

Author: Enterprise AI Solutions
Version: 2.0
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import aiohttp
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time

logger = logging.getLogger(__name__)

@dataclass
class DataSource:
    """Data source configuration"""
    name: str
    url: str
    api_key: Optional[str] = None
    rate_limit: int = 100  # requests per minute
    timeout: int = 30
    retry_attempts: int = 3
    cache_duration: int = 3600  # seconds

@dataclass
class DataQualityMetrics:
    """Data quality assessment metrics"""
    completeness: float
    accuracy: float
    consistency: float
    timeliness: float
    validity: float
    overall_score: float

class DataProcessor:
    """Data processing and validation engine"""
    
    def __init__(self):
        self.data_sources = self._initialize_data_sources()
        self.cache = {}
        self.rate_limits = {}
        self.session = None
        
    def _initialize_data_sources(self) -> Dict[str, DataSource]:
        """Initialize data sources configuration"""
        return {
            "soilgrids": DataSource(
                name="SoilGrids",
                url="https://rest.isric.org/soilgrids/v2.0/properties/query",
                rate_limit=60,
                cache_duration=86400  # 24 hours
            ),
            "worldclim": DataSource(
                name="WorldClim",
                url="https://www.worldclim.org/data/worldclim21.html",
                rate_limit=30,
                cache_duration=2592000  # 30 days
            ),
            "openweather": DataSource(
                name="OpenWeatherMap",
                url="https://api.openweathermap.org/data/2.5/weather",
                api_key=os.getenv("OPENWEATHER_API_KEY"),
                rate_limit=1000,
                cache_duration=3600  # 1 hour
            ),
            "usda_soil": DataSource(
                name="USDA Soil Survey",
                url="https://sdmdataaccess.nrcs.usda.gov/Spatial/SDMNAD83Geographic.wfs",
                rate_limit=50,
                cache_duration=86400
            ),
            "fao_soil": DataSource(
                name="FAO Soil Database",
                url="https://www.fao.org/soils-portal/data-hub/soil-maps-and-databases",
                rate_limit=20,
                cache_duration=604800  # 7 days
            )
        }
    
    async def __aenter__(self):
        """Async context manager entry"""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            connector=aiohttp.TCPConnector(limit=100)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def fetch_comprehensive_soil_data(self, lat: float, lon: float, depth: int = 30) -> Dict[str, Any]:
        """Fetch comprehensive soil data from multiple sources"""
        try:
            logger.info(f"Fetching comprehensive soil data for {lat}, {lon}")
            
            # Create tasks for parallel data fetching
            tasks = [
                self._fetch_soilgrids_data(lat, lon, depth),
                self._fetch_climate_data(lat, lon),
                self._fetch_topography_data(lat, lon),
                self._fetch_land_use_data(lat, lon),
                self._fetch_historical_data(lat, lon)
            ]
            
            # Execute tasks in parallel
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results
            soil_data = {}
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Error fetching data from source {i}: {result}")
                else:
                    soil_data.update(result)
            
            # Validate and clean data
            validated_data = await self._validate_soil_data(soil_data)
            
            # Calculate derived metrics
            enhanced_data = await self._calculate_derived_metrics(validated_data)
            
            logger.info("Comprehensive soil data fetched successfully")
            return enhanced_data
            
        except Exception as e:
            logger.error(f"Error fetching comprehensive soil data: {e}")
            raise
    
    async def _fetch_soilgrids_data(self, lat: float, lon: float, depth: int) -> Dict[str, Any]:
        """Fetch data from SoilGrids API"""
        try:
            await self._check_rate_limit("soilgrids")
            
            params = {
                "lat": lat,
                "lon": lon,
                "property": "phh2o,soc,bdod,clay,sand,silt,cec,ec,nitrogen,phosphorus,potassium",
                "pdepth": f"0-{depth}"
            }
            
            cache_key = f"soilgrids_{lat}_{lon}_{depth}"
            cached_data = self._get_cached_data(cache_key)
            if cached_data:
                return cached_data
            
            async with self.session.get(
                self.data_sources["soilgrids"].url,
                params=params
            ) as response:
                response.raise_for_status()
                data = await response.json()
                
                processed_data = self._process_soilgrids_response(data)
                self._cache_data(cache_key, processed_data)
                
                return processed_data
                
        except Exception as e:
            logger.error(f"Error fetching SoilGrids data: {e}")
            return {}
    
    async def _fetch_climate_data(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch climate data from multiple sources"""
        try:
            climate_data = {}
            
            # Fetch current weather
            weather_data = await self._fetch_current_weather(lat, lon)
            climate_data.update(weather_data)
            
            # Fetch historical climate data
            historical_data = await self._fetch_historical_climate(lat, lon)
            climate_data.update(historical_data)
            
            # Fetch climate projections
            projection_data = await self._fetch_climate_projections(lat, lon)
            climate_data.update(projection_data)
            
            return climate_data
            
        except Exception as e:
            logger.error(f"Error fetching climate data: {e}")
            return {}
    
    async def _fetch_current_weather(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch current weather data"""
        try:
            await self._check_rate_limit("openweather")
            
            params = {
                "lat": lat,
                "lon": lon,
                "appid": self.data_sources["openweather"].api_key,
                "units": "metric"
            }
            
            cache_key = f"weather_{lat}_{lon}"
            cached_data = self._get_cached_data(cache_key)
            if cached_data:
                return cached_data
            
            async with self.session.get(
                self.data_sources["openweather"].url,
                params=params
            ) as response:
                response.raise_for_status()
                data = await response.json()
                
                processed_data = {
                    "temperature": data["main"]["temp"],
                    "humidity": data["main"]["humidity"],
                    "pressure": data["main"]["pressure"],
                    "wind_speed": data["wind"]["speed"],
                    "precipitation": data.get("rain", {}).get("1h", 0),
                    "cloud_cover": data["clouds"]["all"],
                    "weather_condition": data["weather"][0]["description"]
                }
                
                self._cache_data(cache_key, processed_data)
                return processed_data
                
        except Exception as e:
            logger.error(f"Error fetching current weather: {e}")
            return {}
    
    async def _fetch_historical_climate(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch historical climate data"""
        try:
            # This would integrate with climate APIs like WorldClim, NOAA, etc.
            # For now, return placeholder data structure
            return {
                "avg_temperature": None,
                "avg_precipitation": None,
                "temperature_range": None,
                "precipitation_seasonality": None,
                "growing_season_length": None
            }
        except Exception as e:
            logger.error(f"Error fetching historical climate: {e}")
            return {}
    
    async def _fetch_climate_projections(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch climate change projections"""
        try:
            # This would integrate with climate projection APIs
            return {
                "temperature_change": None,
                "precipitation_change": None,
                "extreme_weather_risk": None,
                "adaptation_priority": None
            }
        except Exception as e:
            logger.error(f"Error fetching climate projections: {e}")
            return {}
    
    async def _fetch_topography_data(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch topography and elevation data"""
        try:
            # This would integrate with elevation APIs like Google Elevation, USGS, etc.
            return {
                "elevation": None,
                "slope": None,
                "aspect": None,
                "drainage_area": None,
                "topographic_wetness_index": None
            }
        except Exception as e:
            logger.error(f"Error fetching topography data: {e}")
            return {}
    
    async def _fetch_land_use_data(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch land use and land cover data"""
        try:
            # This would integrate with land use APIs like MODIS, Landsat, etc.
            return {
                "land_cover_type": None,
                "land_use_intensity": None,
                "vegetation_index": None,
                "urbanization_level": None,
                "agricultural_practices": None
            }
        except Exception as e:
            logger.error(f"Error fetching land use data: {e}")
            return {}
    
    async def _fetch_historical_data(self, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch historical soil and agricultural data"""
        try:
            # This would integrate with historical databases
            return {
                "historical_crop_yields": None,
                "fertilizer_use_history": None,
                "soil_testing_history": None,
                "management_practices": None,
                "productivity_trends": None
            }
        except Exception as e:
            logger.error(f"Error fetching historical data: {e}")
            return {}
    
    def _process_soilgrids_response(self, data: dict) -> Dict[str, Any]:
        """Process SoilGrids API response"""
        processed = {}
        
        try:
            properties = data.get("properties", {})
            
            # Process each property
            for prop_name, prop_data in properties.items():
                if isinstance(prop_data, dict) and "mean" in prop_data:
                    mean_value = prop_data["mean"]
                    if isinstance(mean_value, dict):
                        # Get the value for the specified depth
                        for depth_key, value in mean_value.items():
                            if value is not None:
                                processed[f"{prop_name}_{depth_key}"] = value
                    else:
                        processed[prop_name] = mean_value
            
            # Standardize property names
            standardized = self._standardize_property_names(processed)
            
            return standardized
            
        except Exception as e:
            logger.error(f"Error processing SoilGrids response: {e}")
            return {}
    
    def _standardize_property_names(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Standardize property names across data sources"""
        name_mapping = {
            "phh2o": "ph",
            "soc": "organic_carbon",
            "bdod": "bulk_density",
            "cec": "cation_exchange_capacity",
            "ec": "electrical_conductivity"
        }
        
        standardized = {}
        for key, value in data.items():
            # Extract base property name
            base_name = key.split("_")[0]
            standardized_name = name_mapping.get(base_name, base_name)
            standardized[standardized_name] = value
        
        return standardized
    
    async def _validate_soil_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and clean soil data"""
        validated = {}
        
        for key, value in data.items():
            if value is not None:
                # Check for reasonable ranges
                if self._is_valid_soil_value(key, value):
                    validated[key] = value
                else:
                    logger.warning(f"Invalid value for {key}: {value}")
        
        return validated
    
    def _is_valid_soil_value(self, key: str, value: Union[float, int]) -> bool:
        """Check if soil value is within reasonable range"""
        ranges = {
            "ph": (0, 14),
            "organic_carbon": (0, 50),
            "bulk_density": (0.5, 2.5),
            "clay": (0, 100),
            "sand": (0, 100),
            "silt": (0, 100),
            "cation_exchange_capacity": (0, 100),
            "electrical_conductivity": (0, 20),
            "nitrogen": (0, 10),
            "phosphorus": (0, 5),
            "potassium": (0, 5)
        }
        
        if key in ranges:
            min_val, max_val = ranges[key]
            return min_val <= value <= max_val
        
        return True
    
    async def _calculate_derived_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate derived soil metrics"""
        enhanced = data.copy()
        
        try:
            # Calculate soil texture class
            if all(key in data for key in ["clay", "sand", "silt"]):
                enhanced["texture_class"] = self._calculate_texture_class(
                    data["clay"], data["sand"], data["silt"]
                )
            
            # Calculate nutrient ratios
            if "nitrogen" in data and "phosphorus" in data:
                enhanced["np_ratio"] = data["nitrogen"] / data["phosphorus"] if data["phosphorus"] > 0 else None
            
            if "nitrogen" in data and "potassium" in data:
                enhanced["nk_ratio"] = data["nitrogen"] / data["potassium"] if data["potassium"] > 0 else None
            
            # Calculate soil health indicators
            enhanced["soil_health_indicators"] = self._calculate_soil_health_indicators(data)
            
            # Add data quality metrics
            enhanced["data_quality"] = self._assess_data_quality(data)
            
            return enhanced
            
        except Exception as e:
            logger.error(f"Error calculating derived metrics: {e}")
            return data
    
    def _calculate_texture_class(self, clay: float, sand: float, silt: float) -> str:
        """Calculate soil texture class using USDA triangle"""
        # Normalize percentages
        total = clay + sand + silt
        if total == 0:
            return "unknown"
        
        clay_pct = (clay / total) * 100
        sand_pct = (sand / total) * 100
        silt_pct = (silt / total) * 100
        
        # USDA texture triangle classification
        if clay_pct < 10:
            if sand_pct > 85:
                return "sand"
            elif sand_pct > 70:
                return "loamy_sand"
            else:
                return "sandy_loam"
        elif clay_pct < 20:
            if sand_pct > 52:
                return "sandy_loam"
            elif sand_pct > 43:
                return "loam"
            else:
                return "silt_loam"
        elif clay_pct < 35:
            if sand_pct > 45:
                return "sandy_clay_loam"
            elif sand_pct > 20:
                return "clay_loam"
            else:
                return "silty_clay_loam"
        elif clay_pct < 60:
            if sand_pct > 45:
                return "sandy_clay"
            elif sand_pct > 20:
                return "clay"
            else:
                return "silty_clay"
        else:
            return "clay"
    
    def _calculate_soil_health_indicators(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate soil health indicators"""
        indicators = {}
        
        try:
            # Organic matter quality
            if "organic_carbon" in data:
                oc = data["organic_carbon"]
                if oc > 3:
                    indicators["organic_matter_quality"] = "high"
                elif oc > 1.5:
                    indicators["organic_matter_quality"] = "medium"
                else:
                    indicators["organic_matter_quality"] = "low"
            
            # pH status
            if "ph" in data:
                ph = data["ph"]
                if 6.5 <= ph <= 7.5:
                    indicators["ph_status"] = "optimal"
                elif 6.0 <= ph < 6.5 or 7.5 < ph <= 8.0:
                    indicators["ph_status"] = "acceptable"
                else:
                    indicators["ph_status"] = "needs_attention"
            
            # Nutrient balance
            if all(key in data for key in ["nitrogen", "phosphorus", "potassium"]):
                n, p, k = data["nitrogen"], data["phosphorus"], data["potassium"]
                if n > 0 and p > 0 and k > 0:
                    # Check if ratios are within acceptable ranges
                    np_ratio = n / p
                    nk_ratio = n / k
                    
                    if 2 <= np_ratio <= 4 and 1 <= nk_ratio <= 2:
                        indicators["nutrient_balance"] = "balanced"
                    else:
                        indicators["nutrient_balance"] = "imbalanced"
            
            return indicators
            
        except Exception as e:
            logger.error(f"Error calculating soil health indicators: {e}")
            return {}
    
    def _assess_data_quality(self, data: Dict[str, Any]) -> DataQualityMetrics:
        """Assess data quality metrics"""
        total_fields = len(data)
        non_null_fields = sum(1 for v in data.values() if v is not None)
        
        completeness = non_null_fields / total_fields if total_fields > 0 else 0
        
        # Calculate accuracy based on data validation rules
        accuracy = self._calculate_accuracy(data)
        consistency = self._calculate_consistency(data)
        timeliness = self._calculate_timeliness(data)
        validity = self._calculate_validity(data)
        
        overall_score = (completeness + accuracy + consistency + timeliness + validity) / 5
        
        return DataQualityMetrics(
            completeness=completeness,
            accuracy=accuracy,
            consistency=consistency,
            timeliness=timeliness,
            validity=validity,
            overall_score=overall_score
        )
    
    def _calculate_accuracy(self, data: Dict[str, Any]) -> float:
        """Calculate data accuracy based on validation rules"""
        # Check if values are within expected ranges
        accuracy_score = 0.0
        total_checks = 0
        
        for key, value in data.items():
            if value is not None and self._is_valid_soil_value(key, value):
                accuracy_score += 1.0
            total_checks += 1
        
        return accuracy_score / total_checks if total_checks > 0 else 0.0
    
    def _calculate_consistency(self, data: Dict[str, Any]) -> float:
        """Calculate data consistency"""
        # Check for logical consistency between related fields
        consistency_score = 0.0
        total_checks = 0
        
        # Check pH and nutrient availability consistency
        if 'ph' in data and 'nitrogen' in data:
            ph = data['ph']
            nitrogen = data['nitrogen']
            if ph is not None and nitrogen is not None:
                # pH affects nutrient availability
                if 6.0 <= ph <= 8.0 and nitrogen > 0:
                    consistency_score += 1.0
                elif (ph < 6.0 or ph > 8.0) and nitrogen >= 0:
                    consistency_score += 0.8  # Still consistent but less optimal
                total_checks += 1
        
        # Check texture components sum to 100
        texture_fields = ['clay_content', 'sand_content', 'silt_content']
        if all(field in data for field in texture_fields):
            clay = data.get('clay_content', 0) or 0
            sand = data.get('sand_content', 0) or 0
            silt = data.get('silt_content', 0) or 0
            total = clay + sand + silt
            if 95 <= total <= 105:  # Allow 5% tolerance
                consistency_score += 1.0
            total_checks += 1
        
        return consistency_score / total_checks if total_checks > 0 else 0.8
    
    def _calculate_timeliness(self, data: Dict[str, Any]) -> float:
        """Calculate data timeliness"""
        # For real-time data, timeliness is high
        # This would be more sophisticated in a real implementation
        return 0.95
    
    def _calculate_validity(self, data: Dict[str, Any]) -> float:
        """Calculate data validity"""
        # Check if data types and formats are correct
        validity_score = 0.0
        total_fields = 0
        
        for key, value in data.items():
            if value is not None:
                # Check if numeric fields are actually numeric
                if key in ['ph', 'organic_carbon', 'nitrogen', 'phosphorus', 'potassium']:
                    if isinstance(value, (int, float)):
                        validity_score += 1.0
                else:
                    validity_score += 1.0  # Assume other fields are valid
            total_fields += 1
        
        return validity_score / total_fields if total_fields > 0 else 0.0
    
    async def _check_rate_limit(self, source_name: str):
        """Check and enforce rate limits"""
        if source_name not in self.rate_limits:
            self.rate_limits[source_name] = []
        
        now = time.time()
        source_config = self.data_sources[source_name]
        
        # Remove old requests outside the time window
        self.rate_limits[source_name] = [
            req_time for req_time in self.rate_limits[source_name]
            if now - req_time < 60  # 1 minute window
        ]
        
        # Check if we're at the rate limit
        if len(self.rate_limits[source_name]) >= source_config.rate_limit:
            sleep_time = 60 - (now - self.rate_limits[source_name][0])
            if sleep_time > 0:
                logger.info(f"Rate limit reached for {source_name}, sleeping for {sleep_time:.2f} seconds")
                await asyncio.sleep(sleep_time)
        
        # Add current request
        self.rate_limits[source_name].append(now)
    
    def _get_cached_data(self, key: str) -> Optional[Dict[str, Any]]:
        """Get cached data if available and not expired"""
        if key in self.cache:
            data, timestamp = self.cache[key]
            if time.time() - timestamp < 3600:  # 1 hour cache
                return data
            else:
                del self.cache[key]
        return None
    
    def _cache_data(self, key: str, data: Dict[str, Any]):
        """Cache data with timestamp"""
        self.cache[key] = (data, time.time())

# Example usage
async def main():
    """Example usage of the data processing pipeline"""
    async with DataProcessor() as processor:
        try:
            # Fetch comprehensive soil data
            soil_data = await processor.fetch_comprehensive_soil_data(
                lat=28.6139,
                lon=77.2090,
                depth=30
            )
            
            print("=== COMPREHENSIVE SOIL DATA ===")
            print(json.dumps(soil_data, indent=2, default=str))
            
        except Exception as e:
            logger.error(f"Error in main: {e}")

if __name__ == "__main__":
    asyncio.run(main())

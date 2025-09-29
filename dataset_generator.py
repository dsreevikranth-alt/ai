"""
Comprehensive Dataset Generator for Soil Analysis AI Training
============================================================

This module generates comprehensive training datasets for the soil analysis AI system
by integrating multiple data sources and creating synthetic data where needed.

Author: Enterprise AI Solutions
Version: 2.0
"""

import os
import json
import asyncio
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import requests
import aiohttp
from concurrent.futures import ThreadPoolExecutor
import random
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

logger = logging.getLogger(__name__)

@dataclass
class SoilSample:
    """Soil sample data structure"""
    latitude: float
    longitude: float
    depth_cm: int
    ph: float
    organic_carbon: float
    nitrogen: float
    phosphorus: float
    potassium: float
    bulk_density: float
    clay_content: float
    sand_content: float
    silt_content: float
    cation_exchange_capacity: float
    electrical_conductivity: float
    temperature_avg: float
    precipitation_annual: float
    elevation: float
    soil_type: str
    crop_yield: float
    soil_health_score: float
    fertility_level: str
    risk_level: str
    sustainability_score: float

@dataclass
class DatasetConfig:
    """Dataset generation configuration"""
    num_samples: int = 10000
    geographic_bounds: Dict[str, float] = None
    depth_range: Tuple[int, int] = (0, 100)
    include_synthetic: bool = True
    data_quality_threshold: float = 0.8
    output_format: str = "csv"  # csv, parquet, json

class ComprehensiveDatasetGenerator:
    """Comprehensive dataset generator for soil analysis AI training"""
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.data_sources = self._initialize_data_sources()
        self.soil_types = self._initialize_soil_types()
        self.crop_types = self._initialize_crop_types()
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def _initialize_data_sources(self) -> Dict[str, str]:
        """Initialize data source URLs and configurations"""
        return {
            "soilgrids": "https://rest.isric.org/soilgrids/v2.0/properties/query",
            "worldclim": "https://www.worldclim.org/data/worldclim21.html",
            "usda_soil": "https://sdmdataaccess.nrcs.usda.gov/Spatial/SDMNAD83Geographic.wfs",
            "fao_soil": "https://www.fao.org/soils-portal/data-hub/soil-maps-and-databases",
            "crop_yield": "https://www.fao.org/faostat/en/#data/QC"
        }
    
    def _initialize_soil_types(self) -> List[str]:
        """Initialize soil type classifications"""
        return [
            "alfisols", "andisols", "aridisols", "entisols", "gelisols",
            "histosols", "inceptisols", "mollisols", "oxisols", "spodosols",
            "ultisols", "vertisols", "loam", "clay", "sandy_loam", "silt_loam"
        ]
    
    def _initialize_crop_types(self) -> List[str]:
        """Initialize crop type classifications"""
        return [
            "wheat", "rice", "corn", "soybean", "cotton", "sugarcane",
            "potato", "tomato", "onion", "carrot", "lettuce", "spinach",
            "barley", "oats", "rye", "sorghum", "millet", "quinoa"
        ]
    
    async def generate_comprehensive_dataset(self) -> pd.DataFrame:
        """Generate comprehensive soil analysis dataset"""
        try:
            logger.info(f"Generating comprehensive dataset with {self.config.num_samples} samples")
            
            # Generate base samples
            base_samples = await self._generate_base_samples()
            
            # Enhance with real data
            enhanced_samples = await self._enhance_with_real_data(base_samples)
            
            # Add synthetic data if enabled
            if self.config.include_synthetic:
                synthetic_samples = await self._generate_synthetic_samples()
                enhanced_samples = pd.concat([enhanced_samples, synthetic_samples], ignore_index=True)
            
            # Calculate derived features
            enhanced_samples = self._calculate_derived_features(enhanced_samples)
            
            # Add target variables
            enhanced_samples = self._add_target_variables(enhanced_samples)
            
            # Validate and clean data
            cleaned_samples = self._validate_and_clean_data(enhanced_samples)
            
            # Split into train/validation/test sets
            train_data, val_data, test_data = self._split_dataset(cleaned_samples)
            
            # Save datasets
            await self._save_datasets(train_data, val_data, test_data)
            
            logger.info("Comprehensive dataset generated successfully")
            return cleaned_samples
            
        except Exception as e:
            logger.error(f"Error generating comprehensive dataset: {e}")
            raise
    
    async def _generate_base_samples(self) -> pd.DataFrame:
        """Generate base samples with geographic distribution"""
        samples = []
        
        # Define geographic bounds (global coverage)
        if self.config.geographic_bounds:
            bounds = self.config.geographic_bounds
        else:
            bounds = {
                "min_lat": -60, "max_lat": 80,
                "min_lon": -180, "max_lon": 180
            }
        
        for i in range(self.config.num_samples // 2):  # Half real, half synthetic
            # Generate random coordinates
            lat = random.uniform(bounds["min_lat"], bounds["max_lat"])
            lon = random.uniform(bounds["min_lon"], bounds["max_lon"])
            
            # Generate depth
            depth = random.randint(self.config.depth_range[0], self.config.depth_range[1])
            
            # Generate basic soil properties with realistic ranges
            sample = {
                "latitude": lat,
                "longitude": lon,
                "depth_cm": depth,
                "ph": random.uniform(4.0, 9.0),
                "organic_carbon": random.uniform(0.1, 8.0),
                "nitrogen": random.uniform(0.01, 2.0),
                "phosphorus": random.uniform(0.001, 1.0),
                "potassium": random.uniform(0.01, 1.0),
                "bulk_density": random.uniform(0.8, 2.2),
                "clay_content": random.uniform(5, 60),
                "sand_content": random.uniform(10, 80),
                "silt_content": random.uniform(5, 50),
                "cation_exchange_capacity": random.uniform(2, 50),
                "electrical_conductivity": random.uniform(0.1, 10.0),
                "temperature_avg": random.uniform(-10, 35),
                "precipitation_annual": random.uniform(100, 3000),
                "elevation": random.uniform(0, 4000)
            }
            
            samples.append(sample)
        
        return pd.DataFrame(samples)
    
    async def _enhance_with_real_data(self, base_samples: pd.DataFrame) -> pd.DataFrame:
        """Enhance base samples with real data from APIs"""
        enhanced_samples = base_samples.copy()
        
        try:
            # Sample a subset for real data enhancement (to avoid rate limits)
            sample_size = min(1000, len(base_samples))
            sample_indices = random.sample(range(len(base_samples)), sample_size)
            
            async with aiohttp.ClientSession() as session:
                tasks = []
                for idx in sample_indices:
                    lat = base_samples.iloc[idx]["latitude"]
                    lon = base_samples.iloc[idx]["longitude"]
                    task = self._fetch_real_soil_data(session, lat, lon)
                    tasks.append((idx, task))
                
                # Execute tasks in batches to avoid overwhelming APIs
                batch_size = 10
                for i in range(0, len(tasks), batch_size):
                    batch = tasks[i:i + batch_size]
                    results = await asyncio.gather(*[task for _, task in batch], return_exceptions=True)
                    
                    for j, (idx, result) in enumerate(zip([idx for idx, _ in batch], results)):
                        if not isinstance(result, Exception) and result:
                            # Update the sample with real data
                            for key, value in result.items():
                                if value is not None:
                                    enhanced_samples.at[idx, key] = value
                    
                    # Add delay between batches
                    await asyncio.sleep(1)
            
            logger.info(f"Enhanced {sample_size} samples with real data")
            
        except Exception as e:
            logger.error(f"Error enhancing with real data: {e}")
        
        return enhanced_samples
    
    async def _fetch_real_soil_data(self, session: aiohttp.ClientSession, lat: float, lon: float) -> Dict[str, Any]:
        """Fetch real soil data from APIs"""
        try:
            # Fetch from SoilGrids
            params = {
                "lat": lat,
                "lon": lon,
                "property": "phh2o,soc,bdod,clay,sand,silt,cec,ec",
                "pdepth": "0-30"
            }
            
            async with session.get(
                self.data_sources["soilgrids"],
                params=params,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_soilgrids_response(data)
        
        except Exception as e:
            logger.debug(f"Error fetching real soil data for {lat}, {lon}: {e}")
        
        return {}
    
    def _parse_soilgrids_response(self, data: dict) -> Dict[str, Any]:
        """Parse SoilGrids API response"""
        parsed = {}
        
        try:
            properties = data.get("properties", {})
            
            # Extract values
            for prop_name, prop_data in properties.items():
                if isinstance(prop_data, dict) and "mean" in prop_data:
                    mean_value = prop_data["mean"]
                    if isinstance(mean_value, dict):
                        # Get the first available depth value
                        for depth_key, value in mean_value.items():
                            if value is not None:
                                parsed[prop_name] = value
                                break
                    else:
                        parsed[prop_name] = mean_value
            
            # Standardize names
            name_mapping = {
                "phh2o": "ph",
                "soc": "organic_carbon",
                "bdod": "bulk_density",
                "cec": "cation_exchange_capacity",
                "ec": "electrical_conductivity"
            }
            
            standardized = {}
            for key, value in parsed.items():
                standardized_name = name_mapping.get(key, key)
                standardized[standardized_name] = value
            
            return standardized
            
        except Exception as e:
            logger.error(f"Error parsing SoilGrids response: {e}")
            return {}
    
    async def _generate_synthetic_samples(self) -> pd.DataFrame:
        """Generate synthetic samples with realistic correlations"""
        synthetic_samples = []
        
        for i in range(self.config.num_samples // 2):
            # Generate correlated soil properties
            sample = self._generate_correlated_soil_sample()
            synthetic_samples.append(sample)
        
        return pd.DataFrame(synthetic_samples)
    
    def _generate_correlated_soil_sample(self) -> Dict[str, Any]:
        """Generate a soil sample with realistic property correlations"""
        # Generate base properties
        ph = random.uniform(4.0, 9.0)
        organic_carbon = random.uniform(0.1, 8.0)
        clay_content = random.uniform(5, 60)
        
        # Generate correlated properties
        # pH affects nutrient availability
        if ph < 6.0:
            # Acidic soil - lower P availability, higher Al toxicity
            phosphorus = random.uniform(0.001, 0.05)
            aluminum = random.uniform(0.1, 2.0)
        elif ph > 8.0:
            # Alkaline soil - lower micronutrient availability
            phosphorus = random.uniform(0.01, 0.2)
            aluminum = random.uniform(0.01, 0.1)
        else:
            # Neutral soil - optimal conditions
            phosphorus = random.uniform(0.05, 0.3)
            aluminum = random.uniform(0.01, 0.2)
        
        # Organic carbon affects nutrient cycling
        nitrogen = organic_carbon * random.uniform(0.05, 0.15)
        
        # Clay content affects CEC
        cec = clay_content * random.uniform(0.3, 0.8) + random.uniform(2, 10)
        
        # Generate texture components (must sum to 100)
        sand_content = random.uniform(10, 80)
        silt_content = random.uniform(5, 50)
        clay_content = 100 - sand_content - silt_content
        clay_content = max(5, min(60, clay_content))  # Ensure reasonable range
        
        # Adjust other components to maintain sum
        total = sand_content + silt_content + clay_content
        sand_content = (sand_content / total) * 100
        silt_content = (silt_content / total) * 100
        clay_content = 100 - sand_content - silt_content
        
        # Generate location
        lat = random.uniform(-60, 80)
        lon = random.uniform(-180, 180)
        
        # Generate climate data based on location
        temperature_avg = self._estimate_temperature(lat, lon)
        precipitation_annual = self._estimate_precipitation(lat, lon)
        elevation = random.uniform(0, 4000)
        
        return {
            "latitude": lat,
            "longitude": lon,
            "depth_cm": random.randint(0, 100),
            "ph": ph,
            "organic_carbon": organic_carbon,
            "nitrogen": nitrogen,
            "phosphorus": phosphorus,
            "potassium": random.uniform(0.01, 1.0),
            "bulk_density": random.uniform(0.8, 2.2),
            "clay_content": clay_content,
            "sand_content": sand_content,
            "silt_content": silt_content,
            "cation_exchange_capacity": cec,
            "electrical_conductivity": random.uniform(0.1, 10.0),
            "temperature_avg": temperature_avg,
            "precipitation_annual": precipitation_annual,
            "elevation": elevation
        }
    
    def _estimate_temperature(self, lat: float, lon: float) -> float:
        """Estimate temperature based on latitude and longitude"""
        # Simple temperature model based on latitude
        base_temp = 30 - abs(lat) * 0.5  # Decrease with distance from equator
        
        # Add some randomness
        temp_variation = random.uniform(-5, 5)
        
        return base_temp + temp_variation
    
    def _estimate_precipitation(self, lat: float, lon: float) -> float:
        """Estimate precipitation based on location"""
        # Simple precipitation model
        if abs(lat) < 30:  # Tropical/subtropical
            base_precip = random.uniform(800, 2500)
        elif abs(lat) < 60:  # Temperate
            base_precip = random.uniform(400, 1200)
        else:  # Polar
            base_precip = random.uniform(100, 500)
        
        return base_precip
    
    def _calculate_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate derived features from base properties"""
        enhanced_df = df.copy()
        
        try:
            # Calculate texture class
            enhanced_df["texture_class"] = enhanced_df.apply(
                lambda row: self._calculate_texture_class(
                    row["clay_content"], row["sand_content"], row["silt_content"]
                ), axis=1
            )
            
            # Calculate nutrient ratios
            enhanced_df["np_ratio"] = enhanced_df["nitrogen"] / enhanced_df["phosphorus"]
            enhanced_df["nk_ratio"] = enhanced_df["nitrogen"] / enhanced_df["potassium"]
            enhanced_df["pk_ratio"] = enhanced_df["phosphorus"] / enhanced_df["potassium"]
            
            # Calculate soil health indicators
            enhanced_df["organic_matter_quality"] = enhanced_df["organic_carbon"].apply(
                lambda x: "high" if x > 3 else "medium" if x > 1.5 else "low"
            )
            
            enhanced_df["ph_status"] = enhanced_df["ph"].apply(
                lambda x: "optimal" if 6.5 <= x <= 7.5 else "acceptable" if 6.0 <= x <= 8.0 else "needs_attention"
            )
            
            # Calculate climate indices
            enhanced_df["aridity_index"] = enhanced_df["precipitation_annual"] / (enhanced_df["temperature_avg"] + 10)
            enhanced_df["growing_degree_days"] = np.maximum(0, enhanced_df["temperature_avg"] - 10) * 365
            
            # Calculate soil stability indicators
            enhanced_df["structure_stability"] = (
                enhanced_df["organic_carbon"] * 0.3 +
                enhanced_df["clay_content"] * 0.2 +
                enhanced_df["cation_exchange_capacity"] * 0.1
            )
            
            logger.info("Derived features calculated successfully")
            
        except Exception as e:
            logger.error(f"Error calculating derived features: {e}")
        
        return enhanced_df
    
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
    
    def _add_target_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add target variables for training"""
        enhanced_df = df.copy()
        
        try:
            # Calculate soil health score (0-100)
            enhanced_df["soil_health_score"] = self._calculate_soil_health_score(enhanced_df)
            
            # Determine soil type
            enhanced_df["soil_type"] = enhanced_df.apply(
                lambda row: self._determine_soil_type(row), axis=1
            )
            
            # Calculate crop yield potential
            enhanced_df["crop_yield"] = self._calculate_crop_yield_potential(enhanced_df)
            
            # Determine fertility level
            enhanced_df["fertility_level"] = enhanced_df["soil_health_score"].apply(
                lambda x: "high" if x > 80 else "medium" if x > 60 else "low"
            )
            
            # Determine risk level
            enhanced_df["risk_level"] = enhanced_df.apply(
                lambda row: self._determine_risk_level(row), axis=1
            )
            
            # Calculate sustainability score
            enhanced_df["sustainability_score"] = self._calculate_sustainability_score(enhanced_df)
            
            logger.info("Target variables added successfully")
            
        except Exception as e:
            logger.error(f"Error adding target variables: {e}")
        
        return enhanced_df
    
    def _calculate_soil_health_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate comprehensive soil health score"""
        scores = []
        
        for _, row in df.iterrows():
            score = 0
            
            # pH score (0-20 points)
            ph = row["ph"]
            if 6.5 <= ph <= 7.5:
                score += 20
            elif 6.0 <= ph <= 8.0:
                score += 15
            elif 5.5 <= ph <= 8.5:
                score += 10
            else:
                score += 5
            
            # Organic carbon score (0-25 points)
            oc = row["organic_carbon"]
            if oc > 3:
                score += 25
            elif oc > 2:
                score += 20
            elif oc > 1:
                score += 15
            elif oc > 0.5:
                score += 10
            else:
                score += 5
            
            # Nutrient balance score (0-20 points)
            n, p, k = row["nitrogen"], row["phosphorus"], row["potassium"]
            if n > 0 and p > 0 and k > 0:
                np_ratio = n / p
                nk_ratio = n / k
                if 2 <= np_ratio <= 4 and 1 <= nk_ratio <= 2:
                    score += 20
                elif 1 <= np_ratio <= 6 and 0.5 <= nk_ratio <= 3:
                    score += 15
                else:
                    score += 10
            else:
                score += 5
            
            # Structure score (0-20 points)
            cec = row["cation_exchange_capacity"]
            if cec > 20:
                score += 20
            elif cec > 15:
                score += 15
            elif cec > 10:
                score += 10
            else:
                score += 5
            
            # Biological activity score (0-15 points)
            bd = row["bulk_density"]
            if bd < 1.2:
                score += 15
            elif bd < 1.4:
                score += 12
            elif bd < 1.6:
                score += 8
            else:
                score += 5
            
            scores.append(min(100, score))  # Cap at 100
        
        return pd.Series(scores)
    
    def _determine_soil_type(self, row: pd.Series) -> str:
        """Determine soil type based on properties"""
        ph = row["ph"]
        oc = row["organic_carbon"]
        clay = row["clay_content"]
        cec = row["cation_exchange_capacity"]
        
        if oc > 5:
            return "histosols"
        elif ph < 5.5 and clay > 30:
            return "ultisols"
        elif ph > 7.5 and clay > 30:
            return "aridisols"
        elif cec > 25 and clay > 30:
            return "vertisols"
        elif clay > 40:
            return "clay"
        elif row["sand_content"] > 70:
            return "sand"
        else:
            return "loam"
    
    def _calculate_crop_yield_potential(self, df: pd.DataFrame) -> pd.Series:
        """Calculate crop yield potential based on soil properties"""
        # Simple yield model based on soil health and climate
        yield_scores = []
        
        for _, row in df.iterrows():
            base_yield = 0
            
            # Soil health contribution
            soil_health = row["soil_health_score"]
            base_yield += soil_health * 0.5
            
            # Climate contribution
            temp = row["temperature_avg"]
            precip = row["precipitation_annual"]
            
            if 15 <= temp <= 30 and 400 <= precip <= 1200:
                climate_factor = 1.0
            elif 10 <= temp <= 35 and 200 <= precip <= 2000:
                climate_factor = 0.8
            else:
                climate_factor = 0.6
            
            base_yield *= climate_factor
            
            # Add some randomness
            base_yield *= random.uniform(0.8, 1.2)
            
            yield_scores.append(max(0, base_yield))
        
        return pd.Series(yield_scores)
    
    def _determine_risk_level(self, row: pd.Series) -> str:
        """Determine overall risk level"""
        risk_factors = 0
        
        # pH risk
        ph = row["ph"]
        if ph < 5.0 or ph > 8.5:
            risk_factors += 1
        
        # Low organic matter
        if row["organic_carbon"] < 1.0:
            risk_factors += 1
        
        # Poor structure
        if row["bulk_density"] > 1.6:
            risk_factors += 1
        
        # Low CEC
        if row["cation_exchange_capacity"] < 10:
            risk_factors += 1
        
        # High salinity
        if row["electrical_conductivity"] > 4.0:
            risk_factors += 1
        
        if risk_factors >= 3:
            return "high"
        elif risk_factors >= 2:
            return "medium"
        else:
            return "low"
    
    def _calculate_sustainability_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate sustainability score"""
        scores = []
        
        for _, row in df.iterrows():
            score = 0
            
            # Carbon sequestration potential
            if row["organic_carbon"] > 2:
                score += 25
            elif row["organic_carbon"] > 1:
                score += 15
            else:
                score += 5
            
            # Water retention
            if row["clay_content"] > 20 and row["organic_carbon"] > 1:
                score += 25
            elif row["clay_content"] > 10:
                score += 15
            else:
                score += 10
            
            # Nutrient cycling
            if row["organic_carbon"] > 1.5 and row["ph"] > 6:
                score += 25
            elif row["organic_carbon"] > 1:
                score += 15
            else:
                score += 10
            
            # Biodiversity support
            if row["organic_carbon"] > 2 and row["ph"] > 6:
                score += 25
            elif row["organic_carbon"] > 1:
                score += 15
            else:
                score += 10
            
            scores.append(min(100, score))
        
        return pd.Series(scores)
    
    def _validate_and_clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean the dataset"""
        cleaned_df = df.copy()
        
        try:
            # Remove rows with too many missing values
            threshold = len(cleaned_df.columns) * (1 - self.config.data_quality_threshold)
            cleaned_df = cleaned_df.dropna(thresh=threshold)
            
            # Handle outliers
            numeric_columns = cleaned_df.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if col not in ["latitude", "longitude"]:  # Don't clip coordinates
                    Q1 = cleaned_df[col].quantile(0.25)
                    Q3 = cleaned_df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    cleaned_df[col] = cleaned_df[col].clip(lower_bound, upper_bound)
            
            # Fill remaining missing values
            cleaned_df = cleaned_df.fillna(cleaned_df.median())
            
            logger.info(f"Data validation completed. Final dataset size: {len(cleaned_df)}")
            
        except Exception as e:
            logger.error(f"Error validating and cleaning data: {e}")
        
        return cleaned_df
    
    def _split_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train/validation/test sets"""
        try:
            # Split into train (70%) and temp (30%)
            train_data, temp_data = train_test_split(
                df, test_size=0.3, random_state=42, stratify=df["fertility_level"]
            )
            
            # Split temp into validation (15%) and test (15%)
            val_data, test_data = train_test_split(
                temp_data, test_size=0.5, random_state=42, stratify=temp_data["fertility_level"]
            )
            
            logger.info(f"Dataset split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
            
            return train_data, val_data, test_data
            
        except Exception as e:
            logger.error(f"Error splitting dataset: {e}")
            # Fallback to simple split
            train_data, temp_data = train_test_split(df, test_size=0.3, random_state=42)
            val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
            return train_data, val_data, test_data
    
    async def _save_datasets(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame):
        """Save datasets in specified format"""
        try:
            output_dir = Path("datasets")
            output_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if self.config.output_format == "csv":
                train_data.to_csv(output_dir / f"train_data_{timestamp}.csv", index=False)
                val_data.to_csv(output_dir / f"val_data_{timestamp}.csv", index=False)
                test_data.to_csv(output_dir / f"test_data_{timestamp}.csv", index=False)
            elif self.config.output_format == "parquet":
                train_data.to_parquet(output_dir / f"train_data_{timestamp}.parquet", index=False)
                val_data.to_parquet(output_dir / f"val_data_{timestamp}.parquet", index=False)
                test_data.to_parquet(output_dir / f"test_data_{timestamp}.parquet", index=False)
            elif self.config.output_format == "json":
                train_data.to_json(output_dir / f"train_data_{timestamp}.json", orient="records", indent=2)
                val_data.to_json(output_dir / f"val_data_{timestamp}.json", orient="records", indent=2)
                test_data.to_json(output_dir / f"test_data_{timestamp}.json", orient="records", indent=2)
            
            # Save metadata
            metadata = {
                "generated_at": datetime.now().isoformat(),
                "num_samples": len(train_data) + len(val_data) + len(test_data),
                "train_samples": len(train_data),
                "val_samples": len(val_data),
                "test_samples": len(test_data),
                "features": list(train_data.columns),
                "config": asdict(self.config)
            }
            
            with open(output_dir / f"metadata_{timestamp}.json", "w") as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Datasets saved to {output_dir}")
            
        except Exception as e:
            logger.error(f"Error saving datasets: {e}")
            raise

# Example usage
async def main():
    """Example usage of the dataset generator"""
    config = DatasetConfig(
        num_samples=5000,
        include_synthetic=True,
        data_quality_threshold=0.8,
        output_format="csv"
    )
    
    generator = ComprehensiveDatasetGenerator(config)
    
    try:
        dataset = await generator.generate_comprehensive_dataset()
        print(f"Generated dataset with {len(dataset)} samples and {len(dataset.columns)} features")
        print("\nDataset columns:")
        print(dataset.columns.tolist())
        print("\nDataset info:")
        print(dataset.info())
        print("\nFirst few rows:")
        print(dataset.head())
        
    except Exception as e:
        logger.error(f"Error in main: {e}")

if __name__ == "__main__":
    asyncio.run(main())

"""
SPC Controllers for Ion Implantation, RTP, and Oxidation Processes
Statistical Process Control implementations for advanced semiconductor processes
"""

from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from uuid import UUID
import logging

import numpy as np
from sqlalchemy.orm import Session

from ..control.spc_fdc_r2r import (
    SPCChart,
    IndividualsChart,
    EWMAChart,
    CUSUMChart,
    ControlLimits,
    SPCViolation,
    AdaptiveSPCController,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Ion Implantation SPC Controller
# ============================================================================

class IonImplantSPCController:
    """
    SPC controller for ion implantation processes.

    Key parameters monitored:
    - Beam current uniformity
    - Dose accuracy (atoms/cm²)
    - Energy stability (keV)
    - Tilt/twist angle accuracy
    - Throughput (wafers/hour)
    """

    def __init__(self, db: Session, org_id: UUID):
        """
        Initialize ion implant SPC controller.

        Args:
            db: Database session
            org_id: Organization ID
        """
        self.db = db
        self.org_id = org_id

        # SPC charts for key parameters
        self.dose_chart = IndividualsChart()
        self.beam_current_chart = EWMAChart(lambda_param=0.2)
        self.energy_chart = CUSUMChart(k=0.5, h=5.0)

        # Adaptive controllers
        self.adaptive_dose = None
        self.adaptive_beam = None

    def initialize_dose_control(
        self,
        implant_species: str,
        target_dose_cm2: float,
        tolerance_pct: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Initialize SPC for dose control.

        Args:
            implant_species: Ion species (B, P, As, etc.)
            target_dose_cm2: Target dose in atoms/cm²
            tolerance_pct: Tolerance as percentage

        Returns:
            Configuration dictionary
        """
        # Calculate spec limits
        usl = target_dose_cm2 * (1 + tolerance_pct / 100)
        lsl = target_dose_cm2 * (1 - tolerance_pct / 100)

        # Initialize limits (will be calculated from data)
        limits = ControlLimits(
            ucl=usl,
            lcl=lsl,
            center_line=target_dose_cm2,
            usl=usl,
            lsl=lsl,
        )

        self.dose_chart.limits = limits

        # Set up adaptive controller
        self.adaptive_dose = AdaptiveSPCController(
            spc_chart=self.dose_chart,
            window_size=25,
            min_samples_for_update=15,
            drift_confidence=0.95,
        )

        logger.info(
            f"Initialized dose SPC: {implant_species} "
            f"target={target_dose_cm2:.2e} cm⁻² "
            f"tolerance={tolerance_pct}%"
        )

        return {
            "species": implant_species,
            "target_dose": target_dose_cm2,
            "usl": usl,
            "lsl": lsl,
            "tolerance_pct": tolerance_pct,
        }

    def add_dose_measurement(
        self,
        run_id: UUID,
        measured_dose_cm2: float,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Add dose measurement and check SPC.

        Args:
            run_id: Implant run ID
            measured_dose_cm2: Measured dose
            timestamp: Measurement timestamp

        Returns:
            SPC analysis result
        """
        if timestamp is None:
            timestamp = datetime.utcnow()

        # Add to adaptive controller
        limits_updated = False
        drift_info = None

        if self.adaptive_dose:
            limits_updated, drift_info = self.adaptive_dose.add_datapoint(
                value=measured_dose_cm2,
                timestamp=timestamp,
            )

        # Check for violations
        violations = []
        if self.dose_chart.limits:
            violations = self.dose_chart.check_violations(
                data=np.array([measured_dose_cm2]),
                limits=self.dose_chart.limits,
            )

        # Calculate process capability
        cp, cpk = None, None
        if self.adaptive_dose and len(self.adaptive_dose.data_history) >= 20:
            data = np.array(self.adaptive_dose.data_history)
            mean = np.mean(data)
            std = np.std(data)

            if std > 0 and self.dose_chart.limits:
                usl = self.dose_chart.limits.usl
                lsl = self.dose_chart.limits.lsl

                if usl and lsl:
                    cp = (usl - lsl) / (6 * std)
                    cpk = min(
                        (usl - mean) / (3 * std),
                        (mean - lsl) / (3 * std)
                    )

        result = {
            "run_id": str(run_id),
            "measured_dose": measured_dose_cm2,
            "timestamp": timestamp.isoformat(),
            "limits_updated": limits_updated,
            "drift_detected": drift_info is not None,
            "drift_info": drift_info,
            "violations": [
                {
                    "rule": v.rule_name,
                    "severity": v.severity,
                    "description": v.description,
                }
                for v in violations
            ],
            "has_violations": len(violations) > 0,
            "cp": cp,
            "cpk": cpk,
        }

        if self.dose_chart.limits:
            result["current_limits"] = {
                "ucl": self.dose_chart.limits.ucl,
                "lcl": self.dose_chart.limits.lcl,
                "center_line": self.dose_chart.limits.center_line,
            }

        return result

    def monitor_beam_uniformity(
        self,
        beam_currents: List[float],
        target_current_ma: float,
    ) -> Dict[str, Any]:
        """
        Monitor beam current uniformity across wafer.

        Args:
            beam_currents: List of beam current measurements (mA)
            target_current_ma: Target beam current

        Returns:
            Uniformity analysis
        """
        if not beam_currents:
            return {"error": "No beam current data"}

        currents = np.array(beam_currents)

        # Calculate uniformity metrics
        mean_current = np.mean(currents)
        std_current = np.std(currents)
        uniformity_pct = (std_current / mean_current * 100) if mean_current > 0 else 0

        # Check deviation from target
        deviation_pct = abs((mean_current - target_current_ma) / target_current_ma * 100)

        # Beam uniformity specification (typically < 3% for good implants)
        uniformity_spec = 3.0  # %

        return {
            "mean_current_ma": float(mean_current),
            "std_current_ma": float(std_current),
            "uniformity_pct": float(uniformity_pct),
            "uniformity_spec_pct": uniformity_spec,
            "uniformity_ok": uniformity_pct < uniformity_spec,
            "target_current_ma": target_current_ma,
            "deviation_from_target_pct": float(deviation_pct),
            "min_current_ma": float(np.min(currents)),
            "max_current_ma": float(np.max(currents)),
            "range_ma": float(np.max(currents) - np.min(currents)),
        }


# ============================================================================
# RTP (Rapid Thermal Processing) SPC Controller
# ============================================================================

class RTPSPCController:
    """
    SPC controller for RTP processes.

    Key parameters monitored:
    - Temperature uniformity (wafer-to-wafer)
    - Ramp rate accuracy (°C/s)
    - Spike temperature accuracy
    - Process repeatability
    - Lamp power distribution
    """

    def __init__(self, db: Session, org_id: UUID):
        """
        Initialize RTP SPC controller.

        Args:
            db: Database session
            org_id: Organization ID
        """
        self.db = db
        self.org_id = org_id

        # SPC charts for key parameters
        self.temperature_chart = IndividualsChart()
        self.ramp_rate_chart = EWMAChart(lambda_param=0.3)
        self.uniformity_chart = CUSUMChart(k=0.5, h=4.0)

    def initialize_temperature_control(
        self,
        target_temp_c: float,
        tolerance_c: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Initialize SPC for temperature control.

        Args:
            target_temp_c: Target spike temperature
            tolerance_c: Temperature tolerance

        Returns:
            Configuration dictionary
        """
        usl = target_temp_c + tolerance_c
        lsl = target_temp_c - tolerance_c

        limits = ControlLimits(
            ucl=usl,
            lcl=lsl,
            center_line=target_temp_c,
            usl=usl,
            lsl=lsl,
        )

        self.temperature_chart.limits = limits

        logger.info(
            f"Initialized RTP temperature SPC: "
            f"target={target_temp_c}°C ± {tolerance_c}°C"
        )

        return {
            "target_temp_c": target_temp_c,
            "tolerance_c": tolerance_c,
            "usl_c": usl,
            "lsl_c": lsl,
        }

    def analyze_temperature_uniformity(
        self,
        zone_temperatures: Dict[str, float],
        target_temp_c: float,
    ) -> Dict[str, Any]:
        """
        Analyze multi-zone temperature uniformity.

        Args:
            zone_temperatures: Dict of zone_name -> temperature (°C)
            target_temp_c: Target temperature

        Returns:
            Uniformity analysis
        """
        temps = np.array(list(zone_temperatures.values()))

        # Calculate uniformity metrics
        mean_temp = np.mean(temps)
        std_temp = np.std(temps)
        min_temp = np.min(temps)
        max_temp = np.max(temps)
        range_temp = max_temp - min_temp

        # Uniformity as percentage
        uniformity_pct = (std_temp / mean_temp * 100) if mean_temp > 0 else 0

        # Deviation from target
        deviation = mean_temp - target_temp_c

        # RTP uniformity spec (typically < 1% or < 5°C for 1000°C process)
        uniformity_spec_pct = 1.0
        range_spec_c = 5.0

        return {
            "mean_temp_c": float(mean_temp),
            "std_temp_c": float(std_temp),
            "min_temp_c": float(min_temp),
            "max_temp_c": float(max_temp),
            "range_c": float(range_temp),
            "uniformity_pct": float(uniformity_pct),
            "uniformity_spec_pct": uniformity_spec_pct,
            "range_spec_c": range_spec_c,
            "uniformity_ok": uniformity_pct < uniformity_spec_pct or range_temp < range_spec_c,
            "target_temp_c": target_temp_c,
            "deviation_from_target_c": float(deviation),
            "zone_count": len(zone_temperatures),
            "zone_temperatures": zone_temperatures,
        }

    def monitor_ramp_rate(
        self,
        time_series: List[float],
        temp_series: List[float],
        target_ramp_rate_c_per_s: float,
    ) -> Dict[str, Any]:
        """
        Monitor temperature ramp rate accuracy.

        Args:
            time_series: Time points (seconds)
            temp_series: Temperature points (°C)
            target_ramp_rate_c_per_s: Target ramp rate

        Returns:
            Ramp rate analysis
        """
        if len(time_series) < 2 or len(temp_series) < 2:
            return {"error": "Insufficient data for ramp rate calculation"}

        times = np.array(time_series)
        temps = np.array(temp_series)

        # Calculate instantaneous ramp rates
        dt = np.diff(times)
        dT = np.diff(temps)

        ramp_rates = dT / dt  # °C/s

        # Statistics
        mean_ramp = np.mean(ramp_rates)
        std_ramp = np.std(ramp_rates)
        max_ramp = np.max(ramp_rates)

        # Deviation from target
        deviation_pct = abs((mean_ramp - target_ramp_rate_c_per_s) / target_ramp_rate_c_per_s * 100)

        # Typical RTP ramp rate tolerance: ±10%
        tolerance_pct = 10.0

        return {
            "mean_ramp_rate_c_per_s": float(mean_ramp),
            "std_ramp_rate_c_per_s": float(std_ramp),
            "max_ramp_rate_c_per_s": float(max_ramp),
            "target_ramp_rate_c_per_s": target_ramp_rate_c_per_s,
            "deviation_pct": float(deviation_pct),
            "tolerance_pct": tolerance_pct,
            "ramp_rate_ok": deviation_pct < tolerance_pct,
            "data_points": len(ramp_rates),
        }


# ============================================================================
# Oxidation SPC Controller
# ============================================================================

class OxidationSPCController:
    """
    SPC controller for thermal oxidation processes.

    Key parameters monitored:
    - Oxide thickness uniformity
    - Growth rate stability
    - Temperature stability
    - Process time accuracy
    - Refractive index (quality indicator)
    """

    def __init__(self, db: Session, org_id: UUID):
        """
        Initialize oxidation SPC controller.

        Args:
            db: Database session
            org_id: Organization ID
        """
        self.db = db
        self.org_id = org_id

        # SPC charts
        self.thickness_chart = IndividualsChart()
        self.uniformity_chart = EWMAChart(lambda_param=0.2)
        self.growth_rate_chart = CUSUMChart(k=0.5, h=5.0)

        # Adaptive controller for thickness
        self.adaptive_thickness = None

    def initialize_thickness_control(
        self,
        target_thickness_nm: float,
        tolerance_pct: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Initialize SPC for oxide thickness.

        Args:
            target_thickness_nm: Target oxide thickness
            tolerance_pct: Thickness tolerance

        Returns:
            Configuration dictionary
        """
        usl = target_thickness_nm * (1 + tolerance_pct / 100)
        lsl = target_thickness_nm * (1 - tolerance_pct / 100)

        limits = ControlLimits(
            ucl=usl,
            lcl=lsl,
            center_line=target_thickness_nm,
            usl=usl,
            lsl=lsl,
        )

        self.thickness_chart.limits = limits

        # Adaptive controller
        self.adaptive_thickness = AdaptiveSPCController(
            spc_chart=self.thickness_chart,
            window_size=30,
            min_samples_for_update=20,
            drift_confidence=0.95,
        )

        logger.info(
            f"Initialized oxidation thickness SPC: "
            f"target={target_thickness_nm} nm ± {tolerance_pct}%"
        )

        return {
            "target_thickness_nm": target_thickness_nm,
            "tolerance_pct": tolerance_pct,
            "usl_nm": usl,
            "lsl_nm": lsl,
        }

    def add_thickness_measurement(
        self,
        run_id: UUID,
        measured_thickness_nm: float,
        uniformity_pct: Optional[float] = None,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Add thickness measurement and perform SPC analysis.

        Args:
            run_id: Oxidation run ID
            measured_thickness_nm: Measured thickness
            uniformity_pct: Within-wafer uniformity (optional)
            timestamp: Measurement timestamp

        Returns:
            SPC analysis result
        """
        if timestamp is None:
            timestamp = datetime.utcnow()

        # Add to adaptive controller
        limits_updated = False
        drift_info = None

        if self.adaptive_thickness:
            limits_updated, drift_info = self.adaptive_thickness.add_datapoint(
                value=measured_thickness_nm,
                timestamp=timestamp,
            )

        # Check violations
        violations = []
        if self.thickness_chart.limits:
            violations = self.thickness_chart.check_violations(
                data=np.array([measured_thickness_nm]),
                limits=self.thickness_chart.limits,
            )

        # Calculate Cp/Cpk
        cp, cpk = None, None
        if self.adaptive_thickness and len(self.adaptive_thickness.data_history) >= 20:
            data = np.array(self.adaptive_thickness.data_history)
            mean = np.mean(data)
            std = np.std(data)

            if std > 0 and self.thickness_chart.limits:
                usl = self.thickness_chart.limits.usl
                lsl = self.thickness_chart.limits.lsl

                if usl and lsl:
                    cp = (usl - lsl) / (6 * std)
                    cpk = min(
                        (usl - mean) / (3 * std),
                        (mean - lsl) / (3 * std)
                    )

        result = {
            "run_id": str(run_id),
            "measured_thickness_nm": measured_thickness_nm,
            "uniformity_pct": uniformity_pct,
            "timestamp": timestamp.isoformat(),
            "limits_updated": limits_updated,
            "drift_detected": drift_info is not None,
            "drift_info": drift_info,
            "violations": [
                {
                    "rule": v.rule_name,
                    "severity": v.severity,
                    "description": v.description,
                }
                for v in violations
            ],
            "has_violations": len(violations) > 0,
            "cp": cp,
            "cpk": cpk,
        }

        if self.thickness_chart.limits:
            result["current_limits"] = {
                "ucl": self.thickness_chart.limits.ucl,
                "lcl": self.thickness_chart.limits.lcl,
                "center_line": self.thickness_chart.limits.center_line,
            }

        return result

    def analyze_growth_rate(
        self,
        thickness_nm: float,
        time_hours: float,
        temperature_c: float,
    ) -> Dict[str, Any]:
        """
        Analyze oxide growth rate and compare to Deal-Grove model.

        Args:
            thickness_nm: Measured oxide thickness
            time_hours: Oxidation time
            temperature_c: Oxidation temperature

        Returns:
            Growth rate analysis
        """
        # Calculate measured growth rate
        measured_rate_nm_hr = thickness_nm / time_hours if time_hours > 0 else 0

        # Compare to Deal-Grove prediction (if available)
        try:
            from ..physics.oxidation_physics import DealGroveModel

            model = DealGroveModel(oxidation_type="dry")
            predicted_thickness = model.calculate_thickness(
                time_hours=time_hours,
                temperature_c=temperature_c,
            )
            predicted_rate = model.calculate_growth_rate(
                current_thickness_nm=thickness_nm,
                temperature_c=temperature_c,
            )

            deviation_pct = abs((thickness_nm - predicted_thickness) / predicted_thickness * 100)

            return {
                "measured_thickness_nm": thickness_nm,
                "predicted_thickness_nm": predicted_thickness,
                "deviation_pct": float(deviation_pct),
                "measured_rate_nm_hr": float(measured_rate_nm_hr),
                "predicted_rate_nm_hr": float(predicted_rate),
                "time_hours": time_hours,
                "temperature_c": temperature_c,
                "model_available": True,
            }

        except Exception as e:
            logger.warning(f"Deal-Grove model not available: {e}")

            return {
                "measured_thickness_nm": thickness_nm,
                "measured_rate_nm_hr": float(measured_rate_nm_hr),
                "time_hours": time_hours,
                "temperature_c": temperature_c,
                "model_available": False,
            }


# ============================================================================
# Unified SPC Manager
# ============================================================================

class UnifiedSPCManager:
    """
    Unified manager for all SPC controllers.

    Provides a single interface to access SPC for any process type.
    """

    def __init__(self, db: Session, org_id: UUID):
        """
        Initialize unified SPC manager.

        Args:
            db: Database session
            org_id: Organization ID
        """
        self.db = db
        self.org_id = org_id

        # Initialize all controllers
        self.ion_implant = IonImplantSPCController(db, org_id)
        self.rtp = RTPSPCController(db, org_id)
        self.oxidation = OxidationSPCController(db, org_id)

        logger.info(f"Initialized unified SPC manager for org {org_id}")

    def get_controller(self, process_type: str):
        """
        Get SPC controller for process type.

        Args:
            process_type: "ion_implant", "rtp", or "oxidation"

        Returns:
            Appropriate SPC controller
        """
        controllers = {
            "ion_implant": self.ion_implant,
            "rtp": self.rtp,
            "oxidation": self.oxidation,
        }

        controller = controllers.get(process_type.lower())

        if not controller:
            raise ValueError(
                f"Unknown process type: {process_type}. "
                f"Available: {list(controllers.keys())}"
            )

        return controller

    def get_all_statistics(self) -> Dict[str, Any]:
        """
        Get SPC statistics for all process types.

        Returns:
            Dictionary with stats for each process
        """
        stats = {}

        # Ion implant stats
        if self.ion_implant.adaptive_dose:
            stats["ion_implant_dose"] = self.ion_implant.adaptive_dose.get_statistics()

        # RTP stats (would need to add adaptive controllers)
        stats["rtp_temperature"] = {"status": "configured"}

        # Oxidation stats
        if self.oxidation.adaptive_thickness:
            stats["oxidation_thickness"] = self.oxidation.adaptive_thickness.get_statistics()

        return stats

"""
CMP Module - FDC Timeseries Analysis
Feature extraction and analysis of in-situ sensor data
"""
from typing import Dict, Any, List
from sqlalchemy.orm import Session
import numpy as np
from scipy import signal
import logging

from spectra.modules.cmp.models import CMPRun, CMPFdcTrace

logger = logging.getLogger(__name__)


def extract_fdc_features_for_run(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Extract features from FDC traces for a run

    Args:
        run_id: CMPRun ID
        session: Database session

    Returns:
        Dictionary of extracted features
    """
    traces = session.query(CMPFdcTrace).filter_by(run_id=run_id).all()

    if not traces:
        logger.warning(f"No FDC traces found for run {run_id}")
        return {"run_id": run_id, "features": {}}

    features = {"run_id": run_id}

    for trace in traces:
        signal_type = trace.signal_type.value
        prefix = f"{signal_type}_"

        # Get data
        if trace.data_json:
            data = np.array(trace.data_json)
        else:
            logger.warning(f"No data for trace {trace.id}")
            continue

        if len(data) < 2:
            continue

        # Basic statistics
        features[f"{prefix}mean"] = float(np.mean(data))
        features[f"{prefix}std"] = float(np.std(data))
        features[f"{prefix}min"] = float(np.min(data))
        features[f"{prefix}max"] = float(np.max(data))
        features[f"{prefix}range"] = float(np.max(data) - np.min(data))
        features[f"{prefix}rms"] = float(np.sqrt(np.mean(data ** 2)))

        # Slope (linear regression)
        x = np.arange(len(data))
        slope, _ = np.polyfit(x, data, 1)
        features[f"{prefix}slope"] = float(slope)

        # Spectral features (if enough points)
        if len(data) >= 10:
            try:
                freqs, psd = signal.periodogram(data, fs=trace.sample_rate_hz)
                spectral_energy = np.sum(psd)
                peak_freq_idx = np.argmax(psd)
                peak_freq = freqs[peak_freq_idx]

                features[f"{prefix}spectral_energy"] = float(spectral_energy)
                features[f"{prefix}peak_frequency"] = float(peak_freq)
            except Exception as e:
                logger.warning(f"Error computing spectral features: {e}")

    return features

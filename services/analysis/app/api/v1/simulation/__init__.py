"""
Simulation API Endpoints

FastAPI routers for simulation services:
- Diffusion simulation endpoints
- Oxidation simulation endpoints
- Process calibration endpoints
"""

from .routers import health_router as simulation_health_router
from .routers import router as simulation_router

__all__ = ["simulation_router", "simulation_health_router"]

"""Pure-Python, dependency-free attention and KV capacity calculations."""
from .capacity import CapacityQuery, CapacityResult, plan
from .model_spec import ModelSpec, UnsupportedConfigError, spec_from_hf_config

__all__ = [
    "CapacityQuery", "CapacityResult", "ModelSpec", "UnsupportedConfigError",
    "plan", "spec_from_hf_config",
]

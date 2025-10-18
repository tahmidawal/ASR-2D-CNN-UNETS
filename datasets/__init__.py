"""
Dataset classes for super-resolution training
"""

# Registry for dataset creation
_datasets = {}


def register(name):
    """Register a dataset class"""
    def decorator(cls):
        _datasets[name] = cls
        return cls
    return decorator


def make(spec):
    """Create dataset from specification"""
    if isinstance(spec, str):
        name = spec
        args = {}
    else:
        name = spec['name']
        args = spec.get('args', {})

    if name not in _datasets:
        raise ValueError(f"Unknown dataset: {name}")

    return _datasets[name](**args)


# Import datasets after defining register to avoid circular import
from . import poisson2d_sr_dataset
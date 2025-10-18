"""
Model architectures for super-resolution
"""

# Registry for model creation
_models = {}


def register(name):
    """Register a model class"""
    def decorator(cls):
        _models[name] = cls
        return cls
    return decorator


def make(spec, load_checkpoint=None):
    """Create model from specification"""
    if isinstance(spec, str):
        name = spec
        args = {}
    else:
        name = spec['name']
        args = spec.get('args', {})

    if name not in _models:
        raise ValueError(f"Unknown model: {name}")

    model = _models[name](**args)

    if load_checkpoint is not None:
        import torch
        checkpoint = torch.load(load_checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])

    return model


# Import models after defining register to avoid circular import
from . import poisson2d_sr_models
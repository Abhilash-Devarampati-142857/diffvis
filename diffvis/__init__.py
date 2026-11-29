from importlib import import_module

__version__ = "0.2.2"

_SUBMODULES = [
    "calculus",
    "pdes",
    "discrete",
    "ui_controls",
    "vectors",
    "matrices",
    "linalg_viz",
]

_OPTIONAL_FUNCTIONS = [
    ("linalg_viz", "plot_vectors"),
    ("linalg_viz", "plot_eigen_2d"),
    ("vectors", "plot_vectors"),
    ("matrices", "plot_eigen_2d"),
    ("matrices", "plot_transform"),
    ("matrices", "analyze_matrix"),
]

__all__ = ["__version__"]

# Expose existing or newly added submodules as attributes on `diffvis`
for _mod_name in _SUBMODULES:
    try:
        _mod = import_module(f".{_mod_name}", package=__name__)
        globals()[_mod_name] = _mod
        if _mod_name not in __all__:
            __all__.append(_mod_name)
    except ModuleNotFoundError:
        pass

# Expose new top-level helpers if defined in their respective modules
for _src_mod, _fn_name in _OPTIONAL_FUNCTIONS:
    _mod = globals().get(_src_mod)
    if _mod is not None and hasattr(_mod, _fn_name):
        globals()[_fn_name] = getattr(_mod, _fn_name)
        if _fn_name not in __all__:
            __all__.append(_fn_name)

# Preserve any existing top-level symbols already defined earlier in __init__.py
for _existing in list(globals().keys()):
    if not _existing.startswith("_") and _existing not in __all__:
        __all__.append(_existing)

"""
Everything except ``gradspec`` (the lightweight GRADSPEC container reader/
writer, used at reconstruction time by both vendor loaders) is design-time
tooling with heavy optional dependencies (cvxpy, sigpy, torchkbnufft, bokeh,
panel, matplotlib, tyro). Those are resolved lazily on first attribute access
(PEP 562) so that merely reading a GRADSPEC file -- e.g. from the trimmed-down
``ge_recon`` environment -- doesn't require installing the whole waveform-
design toolchain.
"""

import importlib

from .gradspec import (
    GradSpec,
    save_gradspec,
    load_gradspec,
)

_LAZY_ATTRS = {
    "compute_dcf_wrapper": ".dcf",
    "compute_dcf": ".dcf",
    "EPIConfig": ".epi",
    "generate_epi": ".epi",
    "EPSIConfig": ".epsi",
    "gen_epsi_waveform": ".epsi",
    "EPTIConfig": ".epti",
    "generate_epti": ".epti",
    "RosetteConfig": ".rosette",
    "generate_rosette": ".rosette",
    "SpiralConfig": ".spiral",
    "generate_spiral": ".spiral",
    "GradSpecToolConfig": ".gradspec_tool",
    "find_gradspecs": ".gradspec_tool",
    "build_gradspec_tool": ".gradspec_tool",
    "serve_gradspec_tool": ".gradspec_tool",
    "SourceConfig": ".srctar",
    "save_source_target_gradspec": ".srctar",
    "plot_waveforms": ".utils",
    "design_rewinder": ".utils",
    "gradient_a2b_cp": ".utils",
    "min_time_trap_grad": ".utils",
}


def __getattr__(name):
    submodule = _LAZY_ATTRS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(submodule, __name__), name)
    globals()[name] = value  # cache so repeated access skips __getattr__
    return value

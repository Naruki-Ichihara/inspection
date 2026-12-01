"""Mechanical analysis plugins.

Mechanical analyses built on the measured microstructure, one subpackage per field:

* :mod:`.composites`: compressive failure of fibre-reinforced plies.

Dependency rule: plugins may import the core ``inspection`` package; the core never
imports ``inspection.plugin``.
"""

__all__: list[str] = []

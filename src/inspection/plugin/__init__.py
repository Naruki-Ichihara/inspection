"""Analysis plugins.

Analyses built on the measured volume, one subpackage per field:

* :mod:`.composites`: properties and compressive failure of fibre-reinforced plies;
* :mod:`.insegt`: interactive segmentation by dictionary-based label propagation;
* :mod:`.ud_fiber_track`: unidirectional fibres along z one by one (tracking, mending).

Dependency rule: plugins may import the core ``inspection`` package; the core never
imports ``inspection.plugin``.
"""

__all__: list[str] = []

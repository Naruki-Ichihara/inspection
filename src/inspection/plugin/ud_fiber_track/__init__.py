"""Unidirectional fibres one by one, for composites whose fibres run along z.

* :mod:`.tracking`: fibres in 3D from their cross-sections, linked from slice to slice;
* :mod:`.modify`: tracked fibres checked against the orientation and the fibre volume
  fraction, and mended (gaps and overlaps bridged, lines extended to the ends, missing
  fibres filled in, segments realigned, Bézier curves fitted);
* :mod:`.pipeline`: all of it in one run, every setting derived from the fibre diameter.

Only continuous fibres along z are in scope: fibres in other directions, and
discontinuous (short) fibres, are not.
"""

__all__: list[str] = []

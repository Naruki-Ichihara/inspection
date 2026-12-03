# inspection

Analysis of X-ray CT volumes of fibre-reinforced composites: reading, fibre orientation
from the structure tensor, Otsu binarisation with watershed splitting of touching fibres,
an InSegt plugin for interactive segmentation from a few annotated slices, and a
composites plugin for elastic properties, compressive strength and kink initiation.

Documentation: https://naruki-ichihara.github.io/inspection/

## Install

```bash
pip install -e ".[dev]"
```

Python 3.11 or later.

## Develop

```bash
pytest                                    # tests
ruff check src tests && black src tests   # lint, format
cd docs && npm install && npm start       # documentation preview (Node.js 20+)
```

## License

MIT

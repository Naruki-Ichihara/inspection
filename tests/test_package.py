import re

import inspection


def test_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+", inspection.__version__)

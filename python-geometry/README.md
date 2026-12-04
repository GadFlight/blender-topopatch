# Topopatch geometry for Python

Install from the developer download with `python -m pip install ./topopatch-python-geometry.zip`. If NumPy is already available, you can also extract topopatch_geometry.py beside your own script. The module uses ordinary Python and NumPy. Its source is dedicated to the public domain under CC0 1.0.

```python
from topopatch_geometry import quadrangulate

rim = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)]
assert quadrangulate(rim, (0., 0., 1.)) == ((0, 1, 2, 3),)
```

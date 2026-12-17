# SPDX-License-Identifier: CC0-1.0
"""Verify the packaged Python tessellation and density routines with CPython and NumPy."""
from math import isclose, pi, sin
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.topologies import Mesh, band, concave_cap, crowded_band


def main() -> None:
    # Bind the real numerical modules without running Blender's add-on registration.
    package = ModuleType('topopatch')
    package.__path__ = [str(ROOT / 'topopatch')]
    with patch.dict(sys.modules, {'topopatch': package}):
        from topopatch import analysis_engine, batch_tessellation, density_quality
        from topopatch.adaptive_topology import Patch
        from topopatch.topopatch_geometry import quadrangulate
        rim = ((0.,0.,0.), (2.,0.,0.), (3.,1.,0.), (2.,2.,0.), (0.,2.,0.), (-1.,1.,0.))
        faces = quadrangulate(rim,(0.,0.,1.))
        assert faces is not None and len(faces) == 2
        assert {v for face in faces for v in face} == set(range(6))
        assert quadrangulate(rim[:-1],(0.,0.,1.)) is None
        assert quadrangulate(rim,(0.,0.,-1.)) is None
        analysis_engine.allow_native(False)
        cap = concave_cap()
        triangles = batch_tessellation.polygon(np.array(cap.points, dtype=np.float32))
        assert len(triangles) == 3
        cross_products: list[float] = []
        for triangle in triangles:
            a, b, c = (cap.points[i] for i in triangle)
            cross_products.append((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
        assert min(cross_products) > 0 and isclose(sum(cross_products)/2, 2.75)
        crowded = crowded_band()
        regular = band((0., .8, 1.6, 2.4, 3.2, 4.))
        def quality(mesh: Mesh) -> density_quality.Quality:
            return density_quality.measure(Patch(16, mesh.points, mesh.faces))
        a, b = quality(crowded), quality(regular)
        assert isclose(a.area, 4 * 16 * sin(pi/8)) and isclose(a.area, b.area)
        assert a.size > b.size and a.transition > b.transition
        assert b.size < 1e-12 and b.transition < 1e-12
    print('Passed Python concave tessellation, band area and row-spacing checks')


if __name__ == '__main__':
    main()

# SPDX-License-Identifier: CC0-1.0
"""Owned snapshots of completed patch fills before optional surrounding relaxation."""
from dataclasses import dataclass
from typing import TYPE_CHECKING
from .surface import ProjectionStatus
from . import recovery_mesh
if TYPE_CHECKING:
    from .batch_data import MeshData
    from .publication import Publication

@dataclass
class BasePatch:
    """Owned unrelaxed fill derived from the input capture and prepared patch buffers."""
    captured: recovery_mesh.MeshState | None
    faces: tuple[int, ...]
    count: int
    status: ProjectionStatus
    tangent_surroundings: bool = True
    publication: 'Publication | None' = None
    repaired_source: 'MeshData | None' = None
    # The mesh the fill was composed from: a prepared border or whole-region selection.
    fill_source: 'MeshData | None' = None

    @property
    def mesh(self) -> recovery_mesh.MeshState:
        if self.captured is None:
            if self.publication is None:
                raise ValueError('A retained base lost its publication')
            self.captured=self.publication.state.clone()
        return self.captured

    def copy(self) -> 'BasePatch':
        return BasePatch(None if self.captured is None else self.captured.clone(), self.faces, self.count,
                         self.status.snapshot(), self.tangent_surroundings,
                         None if self.publication is None else self.publication.clone(),self.repaired_source,
                         self.fill_source)

    def free(self) -> None:
        self.repaired_source=None
        self.fill_source=None
        if self.captured is not None:
            self.captured.free()
            self.captured=None
        if self.publication is not None:
            self.publication.free()
            self.publication = None

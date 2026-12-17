# SPDX-License-Identifier: CC0-1.0
"""Independent patch specification and local topology replacement tools."""
from importlib import import_module
from typing import Protocol, runtime_checkable
# Blender discovers this metadata with ast.literal_eval before importing the package.
bl_info = {'name': 'Topopatch', 'author': 'GadFlight', 'version': (0, 2, 1), 'blender': (5, 2, 0),
           'location': 'Edit Mode > Vertex', 'category': 'Mesh',
           'description': 'Rebuild and reshape local mesh patches'}


@runtime_checkable
class Registration(Protocol):
    def register(self) -> None: ...
    def unregister(self) -> None: ...


# Loaded by name so that this root imports no module statically. Every module's
# `from . import x` depends on this file, and a static import back into the package would be
# reported as an import cycle for each of them, hiding any real cycle between modules.
registration = import_module('.registration', __package__)
if not isinstance(registration, Registration):
    raise ImportError('topopatch.registration must define register() and unregister()')
register = registration.register
unregister = registration.unregister
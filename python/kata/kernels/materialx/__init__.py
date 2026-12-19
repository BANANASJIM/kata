"""Official MaterialX adapter: the sole place `MaterialX` is imported.

Converts structured material dictionaries to and from standard `open_pbr_surface` `.mtlx` documents,
exposes the official OpenPBR Surface input schema, and runs MaterialX's built-in translation graphs.
"""

from kata.kernels.materialx.document import from_mtlx, to_mtlx
from kata.kernels.materialx.schema import SAMPLER_INPUTS, open_pbr_schema, validate_open_pbr
from kata.kernels.materialx.translate import translate_to_gltf_pbr

__all__ = ["SAMPLER_INPUTS", "from_mtlx", "open_pbr_schema", "to_mtlx", "translate_to_gltf_pbr", "validate_open_pbr"]

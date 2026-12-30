"""What several algorithm files do to a Geometry with a kernel, each written once.

Algorithms cannot import each other, kernels know no Kata type and `kata.core` calls no kernel, so code that needs
both a Geometry and a kernel is shared here. A file belongs here only when it uses both and at least two algorithm
files use it. Nothing here is registered as a step or query, and only algorithms import it.

Other shared code has its own home:

- array math, with plain data in and out: `kata.kernels`
- a Geometry as the arrays a kernel takes, and back: `kata.core.packing`
- names, regions and stable IDs: `kata.core.selection`
- checks of a value or of its elements: `kata.core.value`
- code that one algorithm file uses: that file
"""

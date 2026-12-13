from collections.abc import Mapping

from kata._contract import document, generate, ops
from kata._kata import *  # noqa: F403
from kata._kata import Receipt
from kata._kata import __all__ as __all__

Mapping.register(Receipt)
generate(globals(), ops())
document(globals(), ops())

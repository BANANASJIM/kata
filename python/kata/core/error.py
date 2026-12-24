"""What Kata raises, and what it warns with."""


class Refused(Exception):  # noqa: N818
    """The input cannot hold together: a cycle of live reads, a wrong type, a slot or step that is not there."""


class Failed(Exception):  # noqa: N818
    """An algorithm raised while a step ran. The cause is chained."""


class StepWarning(UserWarning):
    """A change brought warnings its steps did not give before. Turn it off with the filters of `warnings`."""

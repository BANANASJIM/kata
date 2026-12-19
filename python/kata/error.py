"""What Kata raises."""


class Refused(Exception):  # noqa: N818
    """The input cannot hold together: a cycle of live reads, a wrong type, a slot or step that is not there."""


class Failed(Exception):  # noqa: N818
    """An algorithm raised while a step ran. The cause is chained."""

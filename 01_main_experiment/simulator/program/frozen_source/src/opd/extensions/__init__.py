"""Extension interfaces. Baseline must not call these."""

CALLED = False


class DisabledInBaseline(RuntimeError):
    pass


def mark_called() -> None:
    global CALLED
    CALLED = True

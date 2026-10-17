"""One scale for the whole UI: every font size and pixel measure goes through S()."""

UI_SCALE = 1.5


def S(pixels):
    """A UI measure at the current scale."""
    return int(round(pixels * UI_SCALE))


def font(pygame, name, size, bold=False):
    return pygame.font.SysFont(name, S(size), bold=bold)

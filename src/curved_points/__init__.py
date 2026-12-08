"""Unwarp phone videos of Melee on a CRT into flat 73:60 video."""


class CurvedPointsError(Exception):
    """A problem the user can act on (shown as a message, not a traceback)."""

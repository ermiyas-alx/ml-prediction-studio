import re


class ApiError(Exception):
    """Raise anywhere in the backend to return a clean JSON error."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def validate_id(value):
    """IDs are generated server-side; anything else is rejected (blocks path traversal)."""
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ApiError("Invalid identifier.", 400)
    return value

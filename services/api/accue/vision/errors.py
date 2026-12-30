class VisionError(Exception):
    """A user-facing reconstruction failure with a stable code for the frontend."""

    def __init__(self, code: str, message: str, image_index: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.image_index = image_index

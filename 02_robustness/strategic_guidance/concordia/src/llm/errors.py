"""Call failures. Kept separate so tests do not import Concordia."""


class ModelCallError(Exception):
    def __init__(self, kind, message, payload):
        super().__init__(message)
        self.kind = kind
        self.payload = payload

"""Errors raised by the provider layer. `message` is safe to show to an end user and says what to do next."""


class AIError(Exception):
    def __init__(self, message: str, *, code: str | None = None, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.message = message
        self.code = code or type(self).__name__
        self.status = status
        self.retryable = retryable


class AIAuthError(AIError):
    """Key rejected, revoked or lacking permission."""


class AIModelError(AIError):
    """The model does not exist or is not available with this key."""


class AIQuotaError(AIError):
    """Credit or quota exhausted at the provider (never retried)."""


class AIRateLimitError(AIError):
    """Too many requests per minute; retry shortly."""


class AIUnavailableError(AIError):
    """Provider unreachable or overloaded."""


class AIBadResponse(AIError):
    """Empty, blocked or unusable response."""

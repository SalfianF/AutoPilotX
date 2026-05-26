"""Custom exceptions for AutoPilotX."""


class AutoPilotError(Exception):
    """Base exception for AutoPilotX."""
    pass


class ModelLoadError(AutoPilotError):
    """Raised when model loading fails."""
    pass


class InferenceError(AutoPilotError):
    """Raised when inference fails."""
    pass


class GPUNotAvailableError(AutoPilotError):
    """Raised when no GPU is available."""
    pass


class TimeoutError(AutoPilotError):
    """Raised when operation times out."""
    pass


class CircuitBreakerOpen(AutoPilotError):
    """Raised when circuit breaker is open."""
    pass

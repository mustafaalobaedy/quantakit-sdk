"""Exceptions. Each carries a code (matching the QuantaKit Cloud error codes), a message and a hint."""


class QuantaKitError(Exception):
    code = "QK-0000"

    def __init__(self, message: str, hint: str | None = None, code: str | None = None):
        self.message = message
        self.hint = hint
        if code:
            self.code = code
        super().__init__(f"{message}" + (f" Hint: {hint}" if hint else ""))


class CircuitError(QuantaKitError):
    code = "QK-1001"


class IsaError(QuantaKitError):
    code = "QK-1002"


class TranspilerError(QuantaKitError):
    code = "QK-1005"


class AuthError(QuantaKitError):
    code = "QK-2001"


class QuotaError(QuantaKitError):
    code = "QK-3001"


class BackendError(QuantaKitError):
    code = "QK-4001"


class JobError(QuantaKitError):
    code = "QK-5001"

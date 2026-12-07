"""Public exceptions. A timeout never proves that a physical command did not execute."""


class RoboMasterError(Exception):
    """Base library error."""


class ConnectionClosed(RoboMasterError):
    """Transport closed or heartbeat failed."""


class CommandTimeout(RoboMasterError, TimeoutError):
    """No matching acknowledgement arrived before the deadline."""


class CommandRejected(RoboMasterError):
    """Robot explicitly rejected a request."""


class ActionFailed(RoboMasterError):
    """Physical operation failed, was rejected, or its outcome is unknown."""


class ProtocolError(RoboMasterError):
    """Malformed wire payload."""

"""Newline-delimited command frames read from the gateway socket."""

from __future__ import annotations

import json
import select
import socket
from collections.abc import Callable


def _pop_buffered_line(read_buffer: bytearray) -> bytes | None:
    """Pop one newline-delimited frame from buffer."""

    newline = read_buffer.find(b"\n")
    if newline < 0:
        return None
    line = bytes(read_buffer[: newline + 1])
    del read_buffer[: newline + 1]
    return line


def read_command_line(
    client: socket.socket,
    read_buffer: bytearray,
    *,
    block: bool,
) -> bytes | None:
    """Read one newline-delimited frame from socket.

    Returns `None` only for non-blocking polls with no full frame available.
    Returns `b""` on EOF.
    """

    line = _pop_buffered_line(read_buffer)
    if line is not None:
        return line

    while True:
        if not block and not select.select([client], [], [], 0)[0]:
            return None

        chunk = client.recv(1 << 20)
        if not chunk:
            return b""

        read_buffer.extend(chunk)
        line = _pop_buffered_line(read_buffer)
        if line is not None:
            return line

        if not block:
            return None


def make_should_cancel(
    client: socket.socket,
    read_buffer: bytearray,
    pending_lines: list[bytes],
    request_id: str,
) -> Callable[[], bool]:
    """Build a ``should_cancel`` callback for the active request.

    Returns a closure that the engine should call before expensive
    operations.  Each invocation peeks at the socket without blocking.
    On a matched ``cancel_request``, EOF, or internal error the closure
    returns ``True`` and caches the result so subsequent calls stay
    cancelled.
    """
    cancelled: bool = False

    def should_cancel() -> bool:
        nonlocal cancelled
        if cancelled:
            return True
        pending = read_command_line(client, read_buffer, block=False)
        if pending is None:
            return False
        if not pending:
            cancelled = True
            return True
        if _is_matching_cancel_request(pending, request_id):
            cancelled = True
            return True
        pending_lines.append(pending)
        return False

    return should_cancel


def drain_commands(
    client: socket.socket, read_buffer: bytearray, pending_lines: list[bytes]
) -> None:
    """Append every frame that has already arrived to ``pending_lines``.

    A closed connection appends ``b""``, like :func:`read_command_line`.
    """

    while True:
        line = read_command_line(client, read_buffer, block=False)
        if line is None:
            return
        pending_lines.append(line)
        if not line:
            return


def is_cancelled_while_queued(pending_lines: list[bytes], request_id: str) -> bool:
    """Return whether a cancel for a request waits behind it."""

    return any(_is_matching_cancel_request(line, request_id) for line in pending_lines)


def _is_matching_cancel_request(raw_line: bytes, request_id: str) -> bool:
    """Return true when raw frame is cancel for active request."""

    try:
        payload = json.loads(raw_line)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    return (
        payload.get("type") == "cancel_request"
        and payload.get("request_id") == request_id
    )

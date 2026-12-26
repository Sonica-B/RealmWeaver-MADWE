"""
TCP bridge between the Python agents and the Unity client.

Each message is a 4-byte length prefix in network byte order (big-endian, which is
what MADWE-Unity/Assets/Scripts/TileManager.cs reads) followed by that many bytes
of UTF-8 JSON. Every message is a JSON object with a string "type".

Host and port come from MADWE_BRIDGE_HOST and MADWE_BRIDGE_PORT. The default port,
5005, is the one the Unity client connects to.
"""
import json
import logging
import os
import socket
import struct
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

HEADER = struct.Struct("!I")  # unsigned 32-bit length, network byte order
MAX_FRAME_BYTES = 16 * 1024 * 1024  # a corrupt header must not make us allocate 4 GB


def recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    """Read exactly n bytes, or return None if the peer closes first.
    TCP may deliver one message in several pieces, so one recv() is not enough."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def send_frame(sock: socket.socket, message: Dict[str, Any]) -> None:
    data = json.dumps(message).encode("utf-8")
    if len(data) > MAX_FRAME_BYTES:
        raise ValueError(f"message of {len(data)} bytes exceeds {MAX_FRAME_BYTES}")
    sock.sendall(HEADER.pack(len(data)) + data)


def recv_frame(sock: socket.socket) -> Optional[Dict[str, Any]]:
    """Read one message. Returns None when the peer closed the connection.
    Raises ValueError for an oversized or malformed message."""
    header = recv_exact(sock, HEADER.size)
    if header is None:
        return None
    (length,) = HEADER.unpack(header)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"frame of {length} bytes exceeds {MAX_FRAME_BYTES}")
    body = recv_exact(sock, length)
    if body is None:
        return None
    message = json.loads(body.decode("utf-8"))
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise ValueError("a message must be a JSON object with a string 'type'")
    return message


class UnityBridge:
    """Serves one Unity client at a time.

    An incoming message goes to the handler registered for its "type". The handler's
    return value, if any, is sent back with the same "request_id". A handler raises
    ValueError for bad input; the client then gets an error message, not a crash.
    """

    def __init__(self, host: Optional[str] = None, port: Optional[int] = None):
        self.host = host or os.environ.get("MADWE_BRIDGE_HOST", "127.0.0.1")
        self.port = int(port if port is not None else os.environ.get("MADWE_BRIDGE_PORT", 5005))
        self.message_handlers: Dict[str, Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = {}
        self.handler_times_ms: deque = deque(maxlen=1000)
        self.is_connected = False
        self._client: Optional[socket.socket] = None
        self._server: Optional[socket.socket] = None
        self._send_lock = threading.Lock()  # the reader thread and agent threads both send
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._server = socket.create_server((self.host, self.port))
        self.port = self._server.getsockname()[1]  # port 0 asks the OS for a free port
        self._server.settimeout(0.5)  # wake up from accept() to notice stop()
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        logger.info("Unity bridge listening on %s:%d", self.host, self.port)

    def stop(self):
        self._running = False
        for sock in (self._client, self._server):
            if sock is not None:
                try:
                    sock.close()  # also unblocks a recv() in the reader thread
                except OSError:
                    pass
        if self._thread:
            self._thread.join(timeout=2.0)

    def _serve(self):
        while self._running:
            try:
                client, address = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._running:
                    logger.exception("Unity bridge accept failed")
                break
            client.settimeout(None)
            self._client, self.is_connected = client, True
            logger.info("Unity connected from %s", address)
            try:
                while self._running:
                    message = recv_frame(client)
                    if message is None:
                        break
                    self._handle_message(message)
            except (OSError, ValueError, UnicodeDecodeError) as e:
                if self._running:
                    logger.warning("Dropping Unity client after a bad frame: %s", e)
            except Exception:
                # Anything else, such as RecursionError from deeply nested JSON, must
                # cost only this client. Before, it ended the only server thread.
                logger.exception("Dropping Unity client after an unexpected error")
            finally:
                self.is_connected, self._client = False, None
                client.close()
                logger.info("Unity disconnected")

    def _handle_message(self, message: Dict[str, Any]):
        start = time.perf_counter()
        handler = self.message_handlers.get(message["type"])
        response: Optional[Dict[str, Any]]
        if handler is None:
            response = {"type": "error", "message": f"unknown message type {message['type']!r}"}
        else:
            try:
                response = handler(message)
            except ValueError as e:
                response = {"type": "error", "message": str(e)}
            except Exception:
                logger.exception("Handler for %r failed", message["type"])
                response = {"type": "error", "message": "internal error"}
        if response is not None:
            response.setdefault("request_id", message.get("request_id"))
            self.send_message(response)
        self.handler_times_ms.append((time.perf_counter() - start) * 1000)

    def send_message(self, message: Dict[str, Any]) -> bool:
        """Send one message to the connected client. Returns False if none is connected."""
        client = self._client
        if client is None:
            return False
        with self._send_lock:
            try:
                send_frame(client, message)
                return True
            except OSError as e:
                logger.warning("Send to Unity failed: %s", e)
                return False

    def is_alive(self) -> bool:
        """True while the server thread is running and accepting clients"""
        return self._thread is not None and self._thread.is_alive()

    def register_handler(self, message_type: str, handler: Callable):
        self.message_handlers[message_type] = handler

    def get_performance_stats(self) -> Dict[str, float]:
        """Measured time spent inside handlers, in ms. Excludes network time."""
        if not self.handler_times_ms:
            return {}
        times = list(self.handler_times_ms)
        return {
            "avg_handler_ms": sum(times) / len(times),
            "max_handler_ms": max(times),
            "messages": len(times),
        }

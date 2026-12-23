"""Key-Value Database with Write-Ahead Log, CRC32 torn-write recovery, fsync policies, and compaction."""

import os
import struct
import tempfile
import threading
import time
import zlib
from enum import Enum, auto
from pathlib import Path

OP_SET = 1
OP_DEL = 2
# Record header: body_len(u32) | crc32(u32) | op(u8) | key_len(u32) | val_len(u32)
REC_PREFIX_FMT = ">II"
REC_BODY_HDR_FMT = ">BII"
PREFIX_SIZE = struct.calcsize(REC_PREFIX_FMT)
BODY_HDR_SIZE = struct.calcsize(REC_BODY_HDR_FMT)
MAX_RECORD_BYTES = 64 * 1024 * 1024


class FsyncPolicy(Enum):
    ALWAYS = auto()
    INTERVAL = auto()
    MANUAL = auto()


def encode_record(op: int, key: bytes, val: bytes = b"") -> bytes:
    if op not in (OP_SET, OP_DEL):
        raise ValueError(f"Unknown WAL opcode: {op}")
    body = struct.pack(REC_BODY_HDR_FMT, op, len(key), len(val)) + key + val
    if len(body) > MAX_RECORD_BYTES:
        raise ValueError("Record exceeds MAX_RECORD_BYTES")
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return struct.pack(REC_PREFIX_FMT, len(body), crc) + body


def decode_record_at(buf: bytes | memoryview, offset: int) -> tuple[int, bytes, bytes, int] | None:
    """Decode one record at offset; return (op, key, val, next_offset) or None if torn/corrupted."""
    if offset + PREFIX_SIZE > len(buf):
        return None
    body_len, crc = struct.unpack(REC_PREFIX_FMT, buf[offset : offset + PREFIX_SIZE])
    if body_len < BODY_HDR_SIZE or body_len > MAX_RECORD_BYTES:
        return None
    rec_end = offset + PREFIX_SIZE + body_len
    if rec_end > len(buf):
        return None

    body = buf[offset + PREFIX_SIZE : rec_end]
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        return None

    op, klen, vlen = struct.unpack(REC_BODY_HDR_FMT, body[:BODY_HDR_SIZE])
    if op not in (OP_SET, OP_DEL) or BODY_HDR_SIZE + klen + vlen != body_len:
        return None

    key = bytes(body[BODY_HDR_SIZE : BODY_HDR_SIZE + klen])
    val = bytes(body[BODY_HDR_SIZE + klen :])
    return op, key, val, rec_end


class KVStore:
    def __init__(
        self,
        wal_path: str | Path,
        fsync_every_write: bool = True,
        fsync_policy: FsyncPolicy | None = None,
        fsync_interval_ms: float = 50.0,
    ) -> None:
        self.wal_path = Path(wal_path)
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        if fsync_policy is not None:
            self.policy = fsync_policy
        else:
            self.policy = FsyncPolicy.ALWAYS if fsync_every_write else FsyncPolicy.INTERVAL
        self.fsync_interval_s = fsync_interval_ms / 1000.0
        self._last_fsync = time.monotonic()
        self._lock = threading.RLock()
        self.data: dict[bytes, bytes] = {}
        self._replay()
        self._fd = os.open(str(self.wal_path), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)

    def __enter__(self) -> "KVStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._fd >= 0:
                os.fsync(self._fd)
                os.close(self._fd)
                self._fd = -1

    def sync(self) -> None:
        with self._lock:
            if self._fd >= 0:
                os.fsync(self._fd)
                self._last_fsync = time.monotonic()

    def _replay(self) -> None:
        if not self.wal_path.exists():
            return
        raw = self.wal_path.read_bytes()
        view = memoryview(raw)
        offset = 0
        while offset < len(raw):
            decoded = decode_record_at(view, offset)
            if decoded is None:
                break
            op, key, val, offset = decoded
            if op == OP_SET:
                self.data[key] = val
            elif op == OP_DEL:
                self.data.pop(key, None)

        if offset < len(raw):
            with self.wal_path.open("r+b") as f:
                f.truncate(offset)
                f.flush()
                os.fsync(f.fileno())

    def _append_record(self, op: int, key: bytes, val: bytes = b"") -> None:
        rec = encode_record(op, key, val)
        with self._lock:
            if self._fd < 0:
                raise RuntimeError("KVStore is closed")
            written = 0
            while written < len(rec):
                written += os.write(self._fd, rec[written:])
            if self.policy == FsyncPolicy.ALWAYS:
                os.fsync(self._fd)
                self._last_fsync = time.monotonic()
            elif self.policy == FsyncPolicy.INTERVAL:
                now = time.monotonic()
                if (now - self._last_fsync) >= self.fsync_interval_s:
                    os.fsync(self._fd)
                    self._last_fsync = now

    def set(self, key: bytes, val: bytes) -> None:
        with self._lock:
            self._append_record(OP_SET, key, val)
            self.data[key] = val

    def get(self, key: bytes) -> bytes | None:
        with self._lock:
            return self.data.get(key)

    def delete(self, key: bytes) -> bool:
        with self._lock:
            existed = key in self.data
            self._append_record(OP_DEL, key, b"")
            self.data.pop(key, None)
            return existed

    def compact(self) -> None:
        with self._lock:
            fd, tmp_name = tempfile.mkstemp(prefix=".wal_compact_", dir=str(self.wal_path.parent))
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as f:
                    for k, v in self.data.items():
                        f.write(encode_record(OP_SET, k, v))
                    f.flush()
                    os.fsync(f.fileno())

                if self._fd >= 0:
                    os.close(self._fd)
                    self._fd = -1

                os.replace(tmp_name, self.wal_path)
                dir_fd = os.open(str(self.wal_path.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)

                self._fd = os.open(str(self.wal_path), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                if self._fd < 0:
                    self._fd = os.open(str(self.wal_path), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                raise

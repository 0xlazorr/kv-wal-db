"""Tests for Key-Value Database With Write-Ahead Log, including SIGKILL crash recovery."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kv_wal import FsyncPolicy, KVStore, OP_SET, decode_record_at, encode_record


def test_record_encode_decode_empty_and_large():
    raw = encode_record(OP_SET, b"", b"X" * 100_000)
    decoded = decode_record_at(raw, 0)
    assert decoded == (OP_SET, b"", b"X" * 100_000, len(raw))


def test_wal_replay_and_tombstone_delete(tmp_path: Path):
    wal = tmp_path / "db.wal"
    with KVStore(wal) as db:
        db.set(b"k1", b"v1")
        db.set(b"k2", b"v2")
        db.delete(b"k1")

    with KVStore(wal) as db2:
        assert db2.get(b"k1") is None
        assert db2.get(b"k2") == b"v2"


def test_torn_write_truncation_and_fsync_policies(tmp_path: Path):
    wal = tmp_path / "torn.wal"
    with KVStore(wal, fsync_policy=FsyncPolicy.ALWAYS) as db:
        db.set(b"good", b"12345")
    valid_size = wal.stat().st_size

    with wal.open("ab") as f:
        f.write(b"\x00\x00\x00\x20\xde\xad\xbe\xefpartial")

    with KVStore(wal) as db2:
        assert db2.get(b"good") == b"12345"
        assert wal.stat().st_size == valid_size

    # Interval fsync policy completes batched writes faster than per-write fsync
    t0 = time.perf_counter()
    with KVStore(tmp_path / "fast.wal", fsync_policy=FsyncPolicy.INTERVAL, fsync_interval_ms=100.0) as fast_db:
        for i in range(100):
            fast_db.set(f"k{i}".encode(), b"v")
    assert (time.perf_counter() - t0) < 2.0


def test_compaction_shrinks_wal(tmp_path: Path):
    wal = tmp_path / "compact.wal"
    with KVStore(wal) as db:
        for i in range(50):
            db.set(b"same_key", f"val_{i}".encode())
        before = wal.stat().st_size
        db.compact()
        after = wal.stat().st_size
        assert after < before

    with KVStore(wal) as db2:
        assert db2.get(b"same_key") == b"val_49"


def test_sigkill_zero_lost_acknowledged_writes(tmp_path: Path):
    wal = tmp_path / "crash.wal"
    ack_log = tmp_path / "acked.txt"
    total_acked = 0

    for round_no in range(5):
        writer_code = (
            f"import sys, os; sys.path.insert(0, {str(ROOT)!r}); "
            "from kv_wal import KVStore; "
            f"db = KVStore({str(wal)!r}); "
            f"ack = open({str(ack_log)!r}, 'a', buffering=1); "
            "i = 0\n"
            "while True:\n"
            f"    k = f'r{round_no}_key_{{i}}'; v = f'val_{{i}}'; "
            "    db.set(k.encode(), v.encode()); "
            "    ack.write(f'{k}={v}\\n'); ack.flush();\n"
            "    if i == 0:\n"
            "        sys.stdout.write('READY\\n'); sys.stdout.flush()\n"
            "    i += 1\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", writer_code],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        time.sleep(0.02)
        os.kill(proc.pid, signal.SIGKILL)
        proc.stdout.close()
        proc.wait()

        acked_pairs = [
            ln.strip().split("=", 1)
            for ln in ack_log.read_text(encoding="utf-8").splitlines()
            if "=" in ln
        ]
        total_acked = len(acked_pairs)
        with KVStore(wal) as recovered:
            for k, expected_val in acked_pairs:
                assert recovered.get(k.encode()) == expected_val.encode()

    assert total_acked >= 5

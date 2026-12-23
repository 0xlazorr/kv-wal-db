# kv-wal-db

Crash-safe key-value store backed by a CRC32 write-ahead log and atomic compaction.

## Architecture

Appends length-prefixed, CRC32-checked SET and tombstone DEL records to a write-ahead log with configurable fsync policies, truncates torn trailing writes on startup replay, compacts live keys via directory-fsynced atomic replacement, and survives random SIGKILL crashes without losing acknowledged writes.

## Usage & Verification

```bash
pytest -q tests/test_kv_wal.py
```

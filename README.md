# vectord

An in-memory integer-vector database daemon with optional snapshot + WAL
persistence. It stores vectors of 1–32 byte signed or unsigned dimensions,
indexes them by dot product, and speaks a small line-based protocol over a Unix
domain socket.

- Exact brute-force search with cached norms and Cauchy–Schwarz pruning.
- Typed SIMD dot products for 1- and 2-byte dimensions (exact integer
  accumulation) and 4- and 8-byte dimensions (SIMD `f64` FMA); other widths
  use the generic `f64` path.
- Advisory IVF index with exact reranking. `SEARCH` remains exact and never
  consults the index; `SEARCH_ANN` is the opt-in approximate path.
- Runtime element width (1–32 bytes) with an `i256` wire interchange type.
- Stable public vector ids; deleted slots are recycled internally, ids are not.
- Per-vector text payloads.
- Multiple collections, thread-per-connection, shared/exclusive locking.
- Optional snapshot + WAL persistence (`--data-dir`); see [Persistence](#persistence).
- No replication or multi-command transactions.

## Build

Requires Zig 0.17.

```sh
zig build                       # debug build -> zig-out/bin/vectord
zig build -Doptimize=ReleaseFast # fast build for benchmarks
zig build test                  # run the test suite
```

## Run

```sh
./zig-out/bin/vectord [--data-dir DIR] [--wal-sync=MODE] [socket-path]
```

The socket path defaults to `/tmp/vectord.sock`. The daemon runs in the
foreground and serves one thread per connection. A stale socket file from a
previous run is removed at startup.

`Ctrl-C` (`SIGINT`) or `SIGTERM` triggers a graceful shutdown: the daemon stops
accepting connections, wakes and waits for active clients, checkpoints
persistent state, removes the socket file, and exits cleanly.

```sh
zig build run -- /tmp/vectord.sock
zig build run -- --data-dir /var/lib/vectord /tmp/vectord.sock
```

Talk to it with any Unix-socket client, for example `socat`:

```sh
socat - UNIX-CONNECT:/tmp/vectord.sock
```

```text
PING
NEW 2 1 unsigned
ADD 0 1 2
ADD 0 5 6
SETTEXT 0 1 hello world
SEARCH 0 2 5 6
```

## Persistence

Persistence is opt-in. Pass `--data-dir DIR` to enable it; the directory is
created if needed and holds three files:

- `snapshot.bin` — an atomic, checksummed copy of live collections, vector
  bytes, public ids, next-id counters, text payloads, and dropped handle slots.
- `wal.log` — a checksummed, length-prefixed write-ahead log of mutations since
  the last snapshot.
- `LOCK` — an advisory process lock. Only one daemon can use a data directory at
  a time; the lock is released by the OS on exit, so a leftover `LOCK` file
  after a crash does not block restart. Its contents record the owning pid and
  start time for diagnostics, but are not authoritative.

Every state-changing protocol command (`NEW`, `ADD`, `DEL`, `SETTEXT`, `DROP`)
is appended to the WAL before its success response. On startup the daemon loads
the snapshot and replays WAL records with a higher sequence number, then prints
a recovery summary (snapshot presence, collections, applied/skipped WAL
records, and discarded bytes). A partial or corrupt tail from an interrupted
write is truncated. A snapshot is written on graceful shutdown and whenever the
WAL reaches 64 MiB; the WAL is then truncated. Snapshot replacement fsyncs the
snapshot and the data directory before the WAL is truncated, and the WAL
truncation is always fsynced. If a periodic snapshot fails before truncation,
the daemon keeps serving from the WAL and backs off before retrying (4–64 MiB
of additional WAL growth). A crash between snapshot replacement and WAL
truncation is safe because the snapshot records the last applied sequence
number. A failed final checkpoint on shutdown is logged and makes the daemon
exit with a non-zero status.

A corrupt snapshot, a WAL sequence gap, or invalid persisted state fails
startup instead of loading partial state. Snapshot lengths are validated before
allocation, and torn WAL tails are truncated on recovery.

Handles, vector ids, tombstones (ids are never reused), empty collections, and
text payloads survive restarts. The advisory IVF index is **not** persisted:
after a restart `INDEX ... STATUS` reports `none` and `SEARCH_ANN` falls back to
exact search until you rebuild it.

By default (`--wal-sync=page-cache`) each WAL record is written directly to the
operating system page cache and acknowledged there, which survives a process
crash (`SIGKILL`, panic) but not necessarily a power loss. `--wal-sync=periodic`
keeps that per-record page-cache acknowledgement path and adds a background
fsync of dirty WAL data every 10 ms, bounding the power-loss window to roughly
one sync interval plus the fsync duration. A failed background sync marks the
store failed and blocks later mutations; an already-acknowledged mutation is
not guaranteed durable against power loss until the background sync completes.
`--wal-sync=fsync` fsyncs every WAL record before acknowledging it; `--fsync`
remains a compatibility alias for that mode. `--wal-sync=io_uring` uses a
dedicated Linux io_uring ring for each WAL record: the positional write and
fsync are linked and the command is acknowledged only after both complete. It
fails startup rather than silently downgrading if io_uring is unavailable or
blocked. Graceful shutdown always fsyncs the final snapshot.

There are no cross-command transactions, no replication, and no built-in
backup command: stop the daemon and copy the data directory if you need a
consistent external backup.

## Protocol

One command per line, fields separated by spaces, LF-terminated. Commands are
case-sensitive. Every command returns either a success response or an `ERR`
line; the connection stays usable after an error. Request lines are limited to
64 KiB.

| Command | Response | Description |
| --- | --- | --- |
| `PING` | `PONG` | Liveness check. |
| `NEW <dims> <elem_bytes> <signed\|unsigned>` | `OK <collection_id>` | Create a collection. `dims` is 1–2047, `elem_bytes` is 1–32. |
| `LIST` | `OK <n>` + `n` `COLLECTION` lines | List live collections. |
| `ADD <collection_id> <d0> ... <dN>` | `OK <vector_id>` | Add a vector. Values are decimal `i256` and must fit the collection type. |
| `DEL <collection_id> <vector_id>` | `OK <vector_id>` | Delete a vector. Its id is never reused. |
| `SEARCH <collection_id> <k> <q0> ... <qN>` | `OK <n>` + `n` `HIT` lines | Exact top-k by dot product, best first. `k = 0` means all live vectors. |
| `INDEX <collection_id> BUILD [nlist] [nprobe]` | `OK <nlist> <nprobe>` | Build or replace the IVF index. Defaults: `sqrt(live vectors)` centroids and 8 probes. |
| `INDEX <collection_id> STATUS` | `OK <state> <nlist> <nprobe> <indexed>` | Index state (`none`, `ready`, or `dirty`) and live indexed-id count. |
| `INDEX <collection_id> PROBE <nprobe>` | `OK <nprobe>` | Set the probe count for later ANN searches. The reply is the effective, clamped value. |
| `INDEX <collection_id> DROP` | `OK` | Drop the index. Exact search is unaffected. |
| `SEARCH_ANN <collection_id> <k> <q0> ... <qN>` | `OK <n>` + `n` `HIT` lines | IVF candidate search with exact reranking. `k >= 1`. |
| `SETTEXT <collection_id> <vector_id> [text]` | `OK` | Set the payload text (rest of line, may contain spaces). Empty or omitted text clears it. |
| `GETTEXT <collection_id> <vector_id>` | `OK <text>` or `OK` | Read the payload text. |
| `DROP <collection_id>` | `OK` | Deinit a collection. Handles are never reused. |

`HIT <id> <score> [text]` includes the payload text when the vector has one.
Scores are dot products (higher is more similar; ties are ordered by ascending
vector id). The 1- and 2-byte fast paths accumulate in integers and then decode
to `f64`; 4- and 8-byte fast paths use SIMD `f64` FMA, and other widths are
scored directly in `f64`.

`SEARCH_ANN` probes the `nprobe` nearest L2 centroids, collects their vector
ids, and exact-scores those candidates with the same kernel path as `SEARCH`.
It can therefore return fewer than `k` hits when `nprobe` is too small. If the
index is absent or marked dirty by a failed incremental update, `SEARCH_ANN`
automatically falls back to exact search. `INDEX BUILD` is synchronous and
holds the exclusive server lock, so a large build can pause other requests.

### Index notes

The coarse partition is L2 k-means over a deterministic sample of live
vectors. This is a baseline for dot-product data with similar norms; collections
with very different norms may need larger `nprobe` or a metric-aware partition.
Use `STATUS` to see whether the index is `ready` or `dirty`; a dirty index is
repaired by rebuilding it. `DEL` and `ADD` update a ready index after the
vector commit succeeds. The index is rebuildable advisory state and is not
included in snapshots or the WAL.

`LIST` lines have the form:

```text
COLLECTION <handle> <dims> <elem_bytes> <signed|unsigned> <count>
```

### Errors

`ERR <code>`, where code is one of:

`BadRequest`, `UnknownCommand`, `NoSuchCollection`, `NoSuchVector`,
`NoSuchIndex`, `DimensionMismatch`, `ValueOutOfRange`, `InvalidElementType`,
`MaxCollectionsReached`, `Internal`.

## Limits

- Dimensions per vector: 1–2047.
- Bytes per dimension: 1–32.
- Collections per daemon lifetime: 10,000 (dropped handles still occupy a slot).
- Search `k`: 0–65535 (`SEARCH_ANN` requires `k >= 1`).
- IVF centroids: 1–4096 per build; requested values are clamped to the live
  vector count and the training sample size.
- Request line: 64 KiB.

## Stress test

Benchmark graphs comparing the original scalar engine, typed SIMD, and IVF are
in [`docs/benchmarks.md`](docs/benchmarks.md).

The benchmark adds vectors in milestones and reports add/search latency, hit
validation, and daemon RSS:

```sh
python3 scripts/stress_latency.py
```

Quick run:

```sh
python3 scripts/stress_latency.py --vectors 5000 --queries 5 --milestones 1000,5000
```

Useful flags: `--dims`, `--elem-size`, `--unsigned`, `--k`, `--queries`,
`--milestones`, `--no-build`, `--csv`, `--seed`. Run `--help` for the full list.
Latency is client-observed and includes Python socket/parse overhead.

To measure IVF recall, build an index at each milestone and sweep `nprobe`
against the same exact queries:

```sh
python3 scripts/stress_latency.py --vectors 100000 --ann \
    --index-nlist 64 --ann-nprobe 1,2,4,8,16,32,64 \
    --ann-csv /tmp/vectord_ann.csv
```

The harness reports `recall@k` as the mean fraction of each query's exact
top-k ids that `SEARCH_ANN` returned. On the default uniform-random 384-d
int8 workload with 100k vectors, 64 centroids, 25 queries, and seed 42:

| nprobe | recall@10 | ANN p50 ms | exact p50 ms |
| ---: | ---: | ---: | ---: |
| 1 | 0.040 | 0.564 | 3.166 |
| 2 | 0.088 | 0.828 | 3.166 |
| 4 | 0.156 | 1.550 | 3.166 |
| 8 | 0.308 | 3.128 | 3.166 |
| 16 | 0.544 | 5.631 | 3.166 |
| 32 | 0.816 | 10.701 | 3.166 |
| 64 | 1.000 | 17.706 | 3.166 |

This synthetic data is deliberately hard for IVF: uniformly random
high-dimensional vectors have no meaningful clusters, and exact top-k is spread
across many coarse lists. Clustered embeddings should show a much better
recall/latency trade-off. The current index is a correctness-preserving
baseline; exact `SEARCH` remains the recommended correctness oracle.

### SIFT1M

`scripts/run_sift1m.py` loads the ANN-benchmarks SIFT1M HDF5 file, converts
the stored float32 values back to their original uint8 range, and measures
exact and IVF search. It needs `h5py` and `numpy`:

```sh
python3 -m venv /tmp/vectord-venv
/tmp/vectord-venv/bin/pip install h5py numpy

curl -L -o /tmp/sift-128-euclidean.hdf5 \
    https://ann-benchmarks.com/sift-128-euclidean.hdf5

/tmp/vectord-venv/bin/python scripts/run_sift1m.py \
    --hdf5 /tmp/sift-128-euclidean.hdf5 \
    --nlist 1000 --ann-nprobe 1,2,4,8,16,32,64,128
```

On this machine, loading 1M × 128 uint8 vectors took 26.0 s
(~38.5k vectors/s) and 188 MB RSS. Exact dot-product search p50 was
14.44 ms; the IVF build took 84.0 s and raised RSS to 236 MB. Results with
25 queries, `k=10`, and seed-independent SIFT test vectors:

| nprobe | recall@10 | ANN p50 ms | exact p50 ms |
| ---: | ---: | ---: | ---: |
| 1 | 0.360 | 0.413 | 14.436 |
| 2 | 0.524 | 0.603 | 14.436 |
| 4 | 0.688 | 0.958 | 14.436 |
| 8 | 0.864 | 1.703 | 14.436 |
| 16 | 0.924 | 3.114 | 14.436 |
| 32 | 0.980 | 6.364 | 14.436 |
| 64 | 1.000 | 11.944 | 14.436 |
| 128 | 1.000 | 21.730 | 14.436 |

ANN recall here is relative to vectord's exact dot-product results. SIFT's
published ground truth uses L2; the exact dot top-10 overlapped the provided
L2 top-10 by 0.932 on average, so the rankings are close but not identical.
A smaller `nlist` builds faster but needs more probes for the same recall:
with `nlist=256`, `nprobe=8` gave 0.924 recall at 5.42 ms, while
`nlist=1000` reached the same recall with `nprobe=16` at 3.11 ms.

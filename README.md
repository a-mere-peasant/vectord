# vectord

An in-memory integer-vector database daemon. It stores vectors of 1–32 byte
signed or unsigned dimensions, indexes them by dot product, and speaks a small
line-based protocol over a Unix domain socket.

- Exact brute-force search with cached norms and Cauchy–Schwarz pruning.
- Typed SIMD dot products for 1- and 2-byte dimensions, with exact integer
  accumulation; wider types use the generic `f64` path.
- Runtime element width (1–32 bytes) with an `i256` wire interchange type.
- Stable public vector ids; deleted slots are recycled internally, ids are not.
- Per-vector text payloads.
- Multiple collections, thread-per-connection, shared/exclusive locking.
- In-memory only: no persistence, no replication.

## Build

Requires Zig 0.17.

```sh
zig build                       # debug build -> zig-out/bin/vectord
zig build -Doptimize=ReleaseFast # fast build for benchmarks
zig build test                  # run the test suite
```

## Run

```sh
./zig-out/bin/vectord [socket-path]
```

The socket path defaults to `/tmp/vectord.sock`. The daemon runs in the
foreground and serves one thread per connection. A stale socket file from a
previous run is removed at startup.

`Ctrl-C` (`SIGINT`) or `SIGTERM` triggers a graceful shutdown: the daemon stops
accepting connections, wakes and waits for active clients, removes the socket
file, and exits cleanly.

```sh
zig build run -- /tmp/vectord.sock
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
| `SEARCH <collection_id> <k> <q0> ... <qN>` | `OK <n>` + `n` `HIT` lines | Top-k by dot product, best first. `k = 0` means all live vectors. |
| `SETTEXT <collection_id> <vector_id> <text>` | `OK` | Set the payload text (rest of line, may contain spaces). Empty text clears it. |
| `GETTEXT <collection_id> <vector_id>` | `OK <text>` or `OK` | Read the payload text. |
| `DROP <collection_id>` | `OK` | Deinit a collection. Handles are never reused. |

`HIT <id> <score> [text]` includes the payload text when the vector has one.
Scores are dot products (higher is more similar). The 1- and 2-byte fast paths
accumulate in integers and then decode to `f64`; wider elements are scored
directly in `f64`.

`LIST` lines have the form:

```text
COLLECTION <handle> <dims> <elem_bytes> <signed|unsigned> <count>
```

### Errors

`ERR <code>`, where code is one of:

`BadRequest`, `UnknownCommand`, `NoSuchCollection`, `NoSuchVector`,
`DimensionMismatch`, `ValueOutOfRange`, `InvalidElementType`,
`MaxCollectionsReached`, `Internal`.

## Limits

- Dimensions per vector: 1–2047.
- Bytes per dimension: 1–32.
- Collections per daemon lifetime: 10,000 (dropped handles still occupy a slot).
- Search `k`: 0–65535.
- Request line: 64 KiB.

## Stress test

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

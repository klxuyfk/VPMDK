# Server Mode

Server mode keeps one calculator resident in memory and reuses it for many
VASP-style calculation directories. Use it when model loading is a meaningful
part of the runtime. For standalone calculations, runs with different models,
or workflows that need process isolation, run the one-shot CLI from each
calculation directory.

```bash
vpmdk
```

Server mode is available on POSIX systems with Unix-domain sockets. One server
has one calculator and processes calculations serially.

## Quick Start

Create a startup directory whose `BCAR` selects the resident backend:

```text
model_config/
└── BCAR
```

```text
MLP=MACE
MODEL=/models/mace.model
DEVICE=cuda
```

Start the server and submit work:

```bash
vpmdk serve --dir ./model_config --daemon --idle-timeout 3600
vpmdk status
vpmdk run --dir ./calc-001
vpmdk run --dir ./calc-002
vpmdk stop
```

The socket becomes ready only after the calculator has loaded. In automation,
poll `vpmdk status` rather than treating process creation as readiness.

## Operational Model

- The startup process owns the model, device, environment, caches, and
  credentials.
- Accepted calculations enter a FIFO queue and execute one at a time.
- `status` and `stop` remain responsive while a calculation is running.
- Each request uses the same calculation workflow as the one-shot CLI and
  writes outputs into the submitted directory.
- A failed request does not normally terminate the server or later queued work.
- A client timeout stops waiting; it does not cancel an accepted calculation.

To run calculations in parallel, start independent servers with different
sockets and enough CPU/GPU memory.

### Matlantis

`MLP=MATLANTIS` is safe in server mode because one server executes requests
serially. A PFP `ASECalculator` must not be called concurrently, so parallel
Matlantis work requires independent servers (and therefore independent
Estimator/Calculator pairs), not concurrent calls through one server.

The resident path avoids repeated Estimator construction and model-metadata
requests; it does not move PFP inference into the VPMDK process. The benefit is
therefore most visible for batches of short calculations and becomes a smaller
fraction of runtime for long relaxation or MD jobs. On a Matlantis VM with
`pfp-api-client 2.5.1`, six small Si single points were 1.64x faster in one
serial resident including its one-time construction (0.293 s versus 0.482 s
when constructing six calculators). Treat this as a host-specific smoke
measurement, not a performance guarantee.

### Randomness

Each request starts from the server's saved NumPy random state. Identical
stochastic inputs submitted to one server therefore replay the same random
stream. Use different starting inputs, separate servers, or one-shot processes
when independent MD replicas are required.

## Configuration Authority

The startup `BCAR` defines calculator-construction settings. A request may
omit those settings and inherit the resident calculator.

| Request setting | Result |
| --- | --- |
| No request `BCAR` | Inherit the resident calculator. |
| Backend settings omitted | Inherit resident values. |
| Equivalent settings repeated | Accept the request. |
| Different model, device, or construction option | Reject the request with exit code 5. |
| Output or charge-density option | Apply it only to that request. |

Relative model paths are resolved from the directory containing their
respective `BCAR`. Prefer absolute paths in batch and scheduler workflows.
Backend-specific construction tags are listed in the
[BCAR reference](../reference/bcar-tags.md).

Before loading a local `MODEL`, `vpmdk serve` records its size and
nanosecond modification time. For a directory, it records the names, sizes,
and modification times of regular files directly inside it. When this record
changes, a request with an explicit `MODEL` exits with code 5. A request that
inherits `MODEL` receives a warning and uses the weights loaded at startup.
Changing timestamps alone, such as with `touch` or some file copies, can
trigger this check. The check uses metadata and skips nested files.

The environment belongs to the `serve` process and is not copied from later
clients. Set CUDA visibility, cache locations, credentials, and backend
environment variables before starting the server.

DeepMD servers require an explicit model-ordered `DEEPMD_TYPE_MAP`; a
structure-derived map cannot safely be reused across arbitrary requests.

## Socket and Security

Socket selection uses:

1. `--socket PATH`
2. `VPMDK_SOCKET`
3. `${XDG_RUNTIME_DIR:-/tmp}/vpmdk-<uid>/default.sock`

The default directory is private to the current user. Put custom sockets in a
user-owned directory with mode `0700`; do not place predictable socket names
directly in a shared `/tmp`.

On systems that remove `XDG_RUNTIME_DIR` after the last logout, the default
socket can disappear while the daemon is running. When two successive checks
find the socket missing or replaced, the server finishes accepted jobs and
shuts down. To keep a server available after logout, use
`loginctl enable-linger` where supported or choose a persistent location with
`--socket`. Set `--idle-timeout` to release the model when the server is idle.

There is no application-level authentication. Anyone who can connect can ask
the server process to read and write calculation directories using the
server's filesystem permissions. Do not expose the socket through a TCP bridge
or share it across trust boundaries.

Output files use the submitting client's umask when the client supports that
protocol field.

## Commands

Use `vpmdk <command> --help` for the complete option list.

### `serve`

```text
vpmdk serve [--dir DIR] [--bcar PATH] [--socket PATH]
            [--idle-timeout SEC] [--daemon] [--log-file PATH]
```

`--dir` supplies the startup `BCAR`; `--bcar` selects another file.
Without either file, the server warns and uses the normal CHGNet default.
`--idle-timeout` releases an abandoned resident model after an idle period.
Daemon mode writes lifecycle output to `<socket>.log` unless `--log-file`
is supplied. Sending `SIGTERM` or `SIGINT` (Ctrl-C) to the launcher while it
waits for readiness requests best-effort cancellation. The launcher signals
the daemon's process group, then uses `SIGKILL` if needed after a short wait.
A cancelled launcher returns 143 for `SIGTERM` or 130 for `SIGINT` and may
report that the daemon is still shutting down.
The next start handles stale endpoint files. Once the server is ready,
send `SIGTERM` to the server PID reported by `vpmdk status` to drain accepted work.

### `run`

```text
vpmdk run [--dir DIR] [--socket PATH] [--timeout SEC]
```

The client submits an absolute work directory, streams calculation output, and
waits for the terminal result. `--timeout 0` waits indefinitely. There is no
automatic fallback to one-shot execution when the server is unavailable.

### `status`

```text
vpmdk status [--socket PATH] [--json]
```

Status reports lifecycle state, backend identity, PID, uptime, queue counts,
and the current work directory. Use `--json` for scripts.

### `stop`

```text
vpmdk stop [--socket PATH] [--force] [--timeout SEC]
```

Normal stop rejects new work and drains accepted work before removing the
socket. For the standalone `vpmdk serve` process, `--force` rejects queued work,
disconnects the active client, removes the server endpoint, and terminates the
dedicated process even if a calculation is still running. Output from that
calculation may therefore be incomplete. Prefer a normal stop when possible.

A `VPMDKServer` embedded directly in another Python application does not
terminate its host process: by default, force stop rejects and disconnects work
but waits for the active executor to return. Process-level force termination is
enabled only by the standalone CLI entry point.

On Linux, an embedded server using the default executor isolates its filesystem
context with `CLONE_FS`, so a calculation's temporary working-directory change
does not move other host threads. If that facility is unavailable, run the
server as the dedicated `vpmdk serve` process or supply a custom executor that
does not depend on process-wide working-directory changes.

## GPU and Batch Use

Give each server a private socket and a stable device view:

```bash
socket_dir="$(mktemp -d)"
socket="$socket_dir/vpmdk.sock"
cleanup() {
    vpmdk stop --socket "$socket" --timeout 60 >/dev/null 2>&1 || true
    rm -rf "$socket_dir"
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES=0 vpmdk serve \
    --dir ./model_config --socket "$socket" --idle-timeout 3600 &

until vpmdk status --socket "$socket" >/dev/null 2>&1; do
    sleep 0.1
done

for directory in calculations/*; do
    vpmdk run --socket "$socket" --dir "$directory"
done

vpmdk stop --socket "$socket"
```

The bundled [server batch example](https://github.com/klxuyfk/VPMDK/blob/main/examples/server_batch/README.md)
provides a reusable shell script.

## Exit Codes

| Code | Meaning |
| ---: | --- |
| `0` | Success. |
| `1` | Invalid arguments, startup configuration, or calculation input; non-retryable until corrected. |
| `2` | Calculation failed while running in the server; potentially retryable. |
| `3` | Server unavailable or connection lost. |
| `4` | Client timeout. |
| `5` | Request backend settings do not match the resident calculator. |

Exit codes 1 and 2 are intentionally distinct. Code 1 (`input_error`) is a
permanent failure for an unchanged input directory, so a batch driver must not
retry it until the user corrects the input or configuration. Code 2
(`calculation_error`) is the retryable calculation-failure class: it covers
runtime exceptions, out-of-memory failures, and similar errors that may clear
on a later attempt. It does not guarantee that retrying will succeed.

## Python Client

Use the import-light client in orchestration processes:

```python
from vpmdk_client import VPMDKClient

client = VPMDKClient()
print(client.status())
client.run("./calc-001", log_callback=print)
client.stop()
```

The client is synchronous, does not start a server, and never falls back to a
one-shot calculation. Signatures and exceptions are documented in the
[API reference](../reference/api-reference.md#resident-server-client).

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Cannot connect | Verify the socket selection and inspect the server log. The model may still be loading. |
| Exit code 5 | Remove request construction tags to inherit, or start a server with the requested configuration. |
| `MODEL` files changed after startup | Restart the server to use the current weights. To keep using the weights already loaded, omit `MODEL` in the request. |
| Timeout but GPU remains busy | The accepted job continues. Check `status` and its output directory. |
| Idle server retains VRAM | Stop it or configure `--idle-timeout`. |
| Jobs are serial | Start additional servers with separate sockets. |
| Relative paths differ | Use absolute model and cache paths; the server owns the startup environment. |
| Stale path blocks startup | Verify ownership, then remove the stale non-socket entry manually. |

The wire protocol is versioned but is not the recommended integration surface.
Use the CLI or `VPMDKClient` rather than constructing protocol messages
directly.

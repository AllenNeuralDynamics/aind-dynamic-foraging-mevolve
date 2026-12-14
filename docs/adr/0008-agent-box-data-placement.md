# Agents with a shell run in a box that holds only the data they may see

**Status: proposed (#91), for Han to accept.** Han chose Apptainer on the aind nodes after 2026-12-04, in the study 41
harness session. Study 44 builds the box, and study 41 reuses it (handover, 2026-12-14). This
replaces the hook guard proposed in ADR 0007 (#88) for agents that have a shell.

## Decision

An agent that writes and runs its own code can read anything its user can read. Rules and hooks
cannot hold a boundary against that. So the boundary is **where the data is placed**: the agent runs
in an Apptainer box whose only data are the files it may see.

Trust: the program in the box is **untrusted** (it runs code an LLM wrote), so the proxy and the box
must hold against anything it sends. The payload's producer is **trusted but fallible**, so the
payload is checked independently of it. The scan targets a producer's mistakes, including data a
file format keeps after the producer thinks it was dropped (unused categories, schema metadata). A
file crafted to evade the scan is out of scope: producers are this project's own reviewed code.

| Layer | What it does |
|---|---|
| Box | `apptainer exec --containall --no-mount home,tmp,bind-paths --net --network none`. No /allen, no home, no network. Bound in: the checked payload copy (read-only, without the list of held-out mice), the box code (read-only), a fresh output directory and the proxy socket. |
| Proxy (host) | The only way out. A unix socket holding the API key outside the box. Forwards only `POST /v1/messages` (and the free count_tokens) to that exact path, with the body it checked. Lets through only known request fields, beta headers, content blocks (base64 images) and custom tools; anything new to the API is refused until it is priced. Reserves each request's upper bound before it goes upstream and admits it only if spend plus open reservations stays within the dollar cap; a request that would fit once replies in flight settle waits for them. A reply it cannot price is billed at the bound. |
| Relay (box) | `127.0.0.1:8765` → the socket. Programs use `ANTHROPIC_BASE_URL`. |
| Payload scan (host, in the job) | On the node-local copy, before the box starts: every table row carries an allowed ID; no file name, column name, index, value or text names a held-out mouse; the control files hold only IDs, file names and digests. Then the list of held-out mice is removed from the copy. |
| Self-test (box) | Before the program starts: outside paths are absent; every mount point is one the box should have; the network fails; the relay answers; no real key is present. The job clears inherited `APPTAINER_*` / `SINGULARITY_*` variables, which add binds even under `--containall`. |
| Launcher (host) | Checks the payload against its manifest. Checks the allowed and forbidden lists against the tier file itself (sha256-pinned) and the data freeze, independent of the producer and of the run config's own tier names. Refuses a payload with symlinks, a missing image or key file, and a run whose `out/` is not empty. The job runs node-local copies of the payload and the image, each re-checked against the digests recorded at submission. Keeps the ledger and logs in `host/`, which is not bound, so the box cannot reset its own cap. |

Each study owns its payload and its program (MEvolve ADR 0002). The box is the same for all.

## Considered options

- **Cedar containers.** Cedar sessions have open internet. They can read the public S3 snapshot,
  which holds the test mice, and GitHub, where test scores are committed.
- **Hooks on an agent without a shell (ADR 0007).** This works for a scientist agent with fixed
  tools, but not for a program such as AutoDiscovery that runs the code it writes.
- **Claude Code's own sandbox.** This rests on read rules that one config mistake opens. It is not yet
  shown to work on Slurm nodes.

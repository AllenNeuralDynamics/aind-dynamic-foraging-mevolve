# Agents with a shell run in a box that holds only the data they may see

**Status: proposed (#91), for Han to accept.** Han chose Apptainer on the aind nodes after 2026-12-04, in the study 41
harness session. Study 44 builds the box, and study 41 reuses it (handover, 2026-12-14). This
replaces the hook guard proposed in ADR 0007 (#88) for agents that have a shell.

## Decision

An agent that writes and runs its own code can read anything its user can read. Rules and hooks
cannot hold a boundary against that. So the boundary is **where the data is placed**: the agent runs
in an Apptainer box whose only data are the files it may see.

| Layer | What it does |
|---|---|
| Box | `apptainer exec --containall --no-mount home,tmp,bind-paths --net --network none`. No /allen, no home, no network. Bound in: the payload (read-only), the box code (read-only), the output directory and the proxy socket. |
| Proxy (host) | The only way out. A unix socket holding the API key outside the box. Allows only `POST /v1/messages`; refuses typed and server tools, MCP, containers, and url or file sources. Prices every reply and stops at one dollar cap. |
| Relay (box) | `127.0.0.1:8765` → the socket. Programs use `ANTHROPIC_BASE_URL`. |
| Self-test (box) | Before the program starts, checks that: every table row carries an allowed ID; no text or file name names a held-out mouse; the control files hold only IDs, file names and digests; outside paths are absent; the network fails; the relay answers; no real key is present. |
| Launcher (host) | Checks the payload against its manifest. Checks the allowed and forbidden lists against the tier file itself (sha256-pinned), independent of the producer. Refuses a payload with symlinks and a run whose `out/` is not empty. Keeps the ledger and logs in `host/`, which is not bound, so the box cannot reset its own cap. |

Each study owns its payload and its program (MEvolve ADR 0002). The box is the same for all.

## Considered options

- **Cedar containers.** Cedar sessions have open internet. They can read the public S3 snapshot,
  which holds the test mice, and GitHub, where test scores are committed.
- **Hooks on an agent without a shell (ADR 0007).** This works for a scientist agent with fixed
  tools, but not for a program such as AutoDiscovery that runs the code it writes.
- **Claude Code's own sandbox.** This rests on read rules that one config mistake opens. It is not yet
  shown to work on Slurm nodes.

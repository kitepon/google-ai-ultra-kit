# Architecture

## Modules

```mermaid
flowchart LR
  A["AGENTS.md / README.md"] --> M1["colab-visual-qa"]
  A --> M2["decision-router"]
  A --> M3["mcp-role-gate"]
  A --> M4["gcp-credit-guard"]
  A --> S["skills/ guides/"]
  T["tests/"] --> M1 & M2 & M3 & M4
```

| File (under `modules/`) | Owns | Does not own | External |
|---|---|---|---|
| `colab-visual-qa/colab_runner.py` | CLI, intake, queue, GPU race, watchdog, warm handoff, fallback, report, `STATE_DIR` | screenshot capture | Public Colab API, Jupyter proxy of the runtime |
| `colab-visual-qa/remote_infer.py` | prompts, two-pass check, parity | credentials, runtimes | OpenAI-compatible `/v1/chat/completions` |
| `colab-visual-qa/contrast.py` | text boxes and WCAG contrast on the local CPU | network | Pillow, numpy |
| `colab-visual-qa/drive_cache.py` | package and compile cache, manifest, old-generation deletion | model weights, other Drive files | Drive API v3, Python `zstandard` on the VM (`zstd` binary only if it is missing) |
| `colab-visual-qa/consent.py` | one-scope OAuth sign-in, `0600` token file | headless runs | Google OAuth |
| `decision-router/decision_router.py` | typed judgments, stdio MCP | text generation | Gemini Decisions API |
| `mcp-role-gate/mcp_role_gate.py` | tool allowlist proxy | service authentication | any stdio MCP server |
| `gcp-credit-guard/check_credit_budget.py` | reading budget rules | changing billing, live spend | `gcloud` |

## colab-visual-qa data flow

| Step | From -> to | Payload | On failure |
|---|---|---|---|
| 1 | folder -> runner | PNG/JPEG/WebP; first only headers are read (more than 200 readable ones: `too_many_images`; without `LOCAL_VLM_BASE_URL` the settings and token file are checked), then up to 8 threads re-encode to metadata-free `NNNN.png`, numbered in walk order; links are never followed; only regular PNG, JPEG and WebP files of at most 178,956,970 pixels (read from the header), and the images being decoded together hold at most that many | symlinks, secret-like names, unreadable, non-regular and too large files listed in `rejected_inputs`; files with other extensions are skipped, not listed; the early errors carry no contrast results |
| 2 | runner -> CPU | contrast measurement, in parallel | per-image error |
| 3 | runner -> `STATE_DIR` | queue ticket, `runner.lock`, sweep of old intents | - |
| 4 | runner -> Colab API | OAuth token first, then intent `fsync` and one `POST /v1beta/runtimes` per GPU type (`x-goog-user-project` to this host only) | no token: `auth` error or local fallback, no intent; refused: intent removed; unknown outcome: intent kept |
| 5 | runner -> VM | shape and VRAM check, watchdog | runtime deleted, next candidate |
| 6 | runner <-> Drive, VM | cache restore with a short-lived token in `auth/` (removed and verified before screenshots) | cold install (`cache="fallback_cold"`, reason in `cache_note`) |
| 7 | runner -> VM | one `job.tar`, `vllm serve` on localhost, `remote_infer.py` (pass 1, pass 2 with crop and siblings, parity; 8 senders, each preparing its own images); the proxy token is fetched again after long steps | runtime deleted |
| 8 | runner -> Drive, VM | when the cache missed or was broken: save it, after the results are on the host, through a one-file upload session URI, inside what is left of the deadline | job stays successful, `cache_note`; cut off or `auth/` not confirmed gone: runtime deleted, not handed on |
| 9 | runner -> caller | `report.json`, `SHA256SUMS` | exit 1 and an error object |

No colab runtime at all and `LOCAL_VLM_BASE_URL` set: step 7 runs from the host against that server.

## What is not trusted

| From | Accepted | Anything else |
|---|---|---|
| browser -> `consent.py` | `GET /` with this run's `state` and a code or an error; it ends the wait once the page is written | 404, the wait goes on until the redirect or `--timeout`; one thread per connection |
| VM or local model -> `images` | `{"error": true}`, or `findings` (at most 8, known category and severity, `where` 200 and `detail` 300 characters) with a known `pass2` | that image is `status: "error"`, none of the text is copied; names the host did not send are ignored |
| VM or local model -> `parity` | findings of the comparisons in the host's own plan, same limits; their place is copied from the plan | finding dropped, `errors` + 1; a malformed object: no findings, every comparison an error |
| VM -> cache answers | a reason of at most 200 characters; `sha256` and `size` for the manifest | cut, or `failed` |
| exceptions -> report, sweep summary, stderr | the kit's own messages, an HTTP status, a system error with its errno and local file name | the type name only: other texts can quote a URL with a token |

`report.json` is written even for a string that is not valid Unicode (it appears as a JSON escape).

## Other flows

- decision-router: validate locally -> `POST /v1beta/decisions` -> probability; `>= high` yes, `<= low` no, between unsettled. Errors stay errors.
- mcp-role-gate: client -> gate -> upstream. `readonly`: every answer whose `result` has `tools` is filtered, whatever its `id`, other `tools/call` answered `-32601` (notifications dropped), batches judged per element, bad or too deeply nested JSON `-32700`.
- gcp-credit-guard: `gcloud billing budgets list` -> pass only for an account-wide (no project, service, label, subaccount or folder/organization filter) monthly fixed cap on gross cost within the credit, or a near-zero cap on net cost, that notifies someone.
- decision-router over MCP: batches accepted; bad shapes answered `-32600`/`-32602`, notifications stay silent. Lines with a `tools/call` run on 8 threads (a batch is one unit), so replies can come in any order; each is one whole line. An unexpected error is `-32603` for that `id`. End of input waits for all accepted calls; a client that stops reading drops the calls not started.

## Public interfaces

| Command | Exit | Output | State |
|---|---|---|---|
| `colab_runner.py run <dir> --out <out>` | 0 / 1 / 2 (usage) | `<out>/report.json`, `SHA256SUMS` | `STATE_DIR` (`0700`): `runner.lock`, `queue/`, `intents/`, `warm_lease.json`, `drive-cache.json` |
| `colab_runner.py sweep` | 0 / 1 / 2 (usage) | `runner_active`, `swept_intents`, `confirmed_404`, `still_in_flight`, `cleaned_tickets` | same |
| `consent.py --scope colab\|drive --client-secret <json> --out <file>` | 0 / 1 / 2 (usage) / 130 (cancelled) | token file, `0600` | local file |
| `decision_router.py yes-no\|route\|batch\|mcp` | 0 / 1 / 2 | JSON | none |
| `mcp_role_gate.py [-h\|--help] -- <cmd>` | child's; 0 help; 2 bad setup; 127/126 cannot start | filtered JSON-RPC, or usage | none |
| `check_credit_budget.py --billing-account <id> --tier pro\|5x\|20x` | 0 / 1 / 2 (usage) | JSON with `create_command` | none |

## Runner states

| State | Event | Next |
|---|---|---|
| IDLE | no valid image | DONE (no lock, no cloud call) |
| IDLE | images | QUEUED (ticket locked, waiting for `runner.lock`) |
| QUEUED | lock acquired | SWEEPING (dead tickets, expired lease, old intents) |
| SWEEPING | no Colab OAuth token | FALLBACK if configured, else FAILED with `auth`; lease kept, no intent |
| SWEEPING | live warm lease and server answers | READY |
| SWEEPING | no lease, or unusable (deleted) | RACING |
| SWEEPING | unusable warm runtime, delete not confirmed | RACING; intent kept, the run ends `stop_unconfirmed` |
| SWEEPING | SIGINT, SIGTERM or deadline while the warm runtime is checked | RELEASING (never RACING or FALLBACK) |
| RACING | a runtime passes the check | SETUP; losers drained in the background until their operation is done, then deleted |
| RACING | all refused or window over | FALLBACK if configured, else FAILED |
| RACING | SIGINT, SIGTERM or deadline, also while the losers are drained | RELEASING, then `aborted` (never FALLBACK) |
| SETUP | cache broken | SETUP with a forced cold install; the cache entry is dropped |
| SETUP, INFER | error, deadline, SIGINT, SIGTERM | RELEASING |
| INFER | results read, cache save due | SAVING |
| SAVING | saved or failed | as INFER done |
| SAVING | deadline, SIGINT, SIGTERM | RELEASING (result kept, nothing more run on the VM) |
| INFER | done, another ticket is waiting, runtime younger than 80 min | WARM (lease and VM deadline 180 s) |
| INFER | done otherwise | RELEASING |
| RELEASING | GET answers 404 | DONE |
| RELEASING | not confirmed | ORPHAN: intent kept, `stop_unconfirmed`; the VM watchdog and the next `sweep`/`run` remove it |

After a crash or restart everything needed is in `STATE_DIR`: the kernel releases the locks of a dead process, intents name
every runtime that may exist. The watchdog inside the VM exists only once a runtime has passed its check; before that the
intent on disk is the only record, and the next `run` or `sweep` removes the runtime.

## Cancel

Cancel is SIGINT, SIGTERM or the deadline. The first one is accepted and later ones are ignored until `report.json` is
written. Unstarted intake is dropped, requests to a local model are abandoned (daemon threads), and contrast measuring stops
before the next image (at most 1 s is waited for the one in progress); what was measured goes into the report. Deleting a
rented runtime still comes first: a cancel that arrives during the release is remembered and ends the run after the
deletes. An unusable warm runtime whose delete is never confirmed keeps its intent, and the run reports
`stop_unconfirmed` whether the race is won, refused or replaced by the local model. Once the inspection result is on
the host, a cancel only skips the cache save and the unmeasured images: exit 0, `partial` if images are unmeasured.

## Measured on a real runtime

Colab A100 80 GB, 19 screenshots per run, time from the passed runtime check until `vllm serve` is ready. A change had to
gain at least 30 s on the median to be worth it.

| Variant | Runs | Median | Outcome |
|---|---|---|---|
| no cache | 3 | 688 s | baseline |
| download the weights while `pip` runs | 3 | 671 s | 18 s faster: not adopted (the download slows `pip` down) |
| Drive package and compile cache, hit | 1 (plus 1 independent log) | 435 s; the log's install and load steps took 505 s against 697 s without the cache | kept as it is |

The cache figure rests on one measured hit run and one independent cache-hit log: no GPU was free for more runs.

## Guards

| Guard | Protects against | Way out |
|---|---|---|
| intake filter; no refresh token on the VM | secret exposure | blocked files are only listed; other images proceed |
| intents, confirmed delete, VM watchdog, `sweep` skips an active runner | paid runtime left running; killing a live job | next run or sweep reaps; kernel frees dead locks |
| `drive.file` only, one scope per token, checksum verification | exposing or overwriting the user's Drive files | any Drive problem degrades to a cold install |
| MCP allowlist | agents writing to shared state | per-call error keeps the session; `MCP_ROLE=curator` for writes |

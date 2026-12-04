# InferGrid

**[Open the live demo](https://aariv.xyz/infergrid/)** | [Watch the archived demo video](video/demo.mp4) | [View the share card](img/og.png)

The archived video predates the latest repairs; `video/SUBMISSION.md` records that scope.

A deterministic GPU memory and serving-capacity workbench. Architecture codenames identify reference shape fixtures, not published checkpoints. Hardware figures are fixed reference specifications; hourly rates and efficiency factors are illustrative inputs. No measured cluster benchmark is claimed.

## Workbench

- Recompute weights, KV cache, activation and runtime allowances for a selected architecture and parallel layout.
- Inspect analytical prefill and decode estimates from memory bandwidth, compute throughput and communication assumptions.
- Route seeded synthetic requests across configured pools and compare the policies on the same workload.
- Sweep hardware layouts, weight precision, context length, configuration and concurrency.
- Compare five serving strategies on one scenario, including weight only INT8, INT4 with FP8 KV, speculative decoding, and continuous batching with paged KV.
- Plot throughput against inter token latency for batches 1 to 64, with the memory wall and the 50 ms interactive ceiling marked.
- Inspect an optional compatible endpoint or synthetic offline stream replay.
- Generate configuration examples with explicit checkpoint and container placeholders.

## Serving audit, bookmarks and self tests

The serving lab exports one deterministic capacity brief as JSON, CSV or Markdown. The brief carries an unkeyed SHA-256 digest over its canonical payload for tamper detection; it is not a signature. Any exported JSON can be pasted back into the page to recompute and compare the digest. CSV cells are escaped against formula injection and stripped of line breaks.

A strict `#ig=` URL hash encodes the normalized scenario so a configuration can be bookmarked or shared. Fields outside the whitelist or outside allowed ranges are rejected or clamped on decode.

The Run self tests panel executes the same invariants the Node suite covers, including SHA-256 known answer vectors, KV scaling linearity, VRAM conservation, quantization byte order, the roofline bound, CSV escaping, tamper detection and the batch sweep monotonicity.

## Math and planner outputs

KV bytes per token are `2 * layers * KV heads * head dimension * bytes`. Per-device head and layer counts use ceiling division; capacity is allocated in token blocks. Per-GPU weight memory uses the fullest pipeline stage, with input and output embeddings placed on the pipeline end stages rather than averaged across every stage. Weight quantization retains 16-bit embedding and output matrices.

`kvCapacityEnvelope` reports the exact sequence length used by the footprint. `configSensitivity` reports normalized inputs, including utilization clamps. `throughputCurve` retains verdicts for every sample and excludes batches that cannot fit from the plotted curve and reported peak.

`routingLoadBalance` derives the Gini coefficient from actual routed request counts. Its finite-pool maximum is `(n - 1) / n`; zero-traffic output retains each pool with zero share.

## Export and probe limits

Configuration exports are templates. Replace `your-org/your-checkpoint` with a real checkpoint matching the architecture and selected precision, choose a tested runtime image, and check runtime flags. The API accepts a validated `modelRepository` owner/name identifier. Neither checkpoint existence nor deployment success is asserted. Generated listeners and published ports bind loopback by default, and generated model caches are isolated from the host user's shared cache. Expose an inference port only behind authentication on a firewall restricted private network after explicit review.

The default probe URL is `http://localhost:8000/v1`. Live calls require your endpoint to support cross-origin requests. Credentials stay in the current page state, and replay data is explicitly synthetic.

## Run and verify

Node 18 or newer, with no package installation.

```bash
npm test
```

The classic-script workbench can open from `index.html`. Fonts are self hosted and their upstream licenses are included in `fonts/LICENSES.txt`.

## Files

- `js/engine.js` contains memory, roofline, routing, export, probe and planner functions.
- `js/serving-lab.js` contains the strategy comparator, batch sweep, digest briefs, bookmark codec and self tests.
- `js/render.js` produces the same tables and SVGs the controller uses.
- `js/app.js`, `index.html` and `styles.css` contain the interactive workbench.
- `tests/` covers math, mounted output, sweeps, exact labels, placeholder handling and content.
- `DEVPOST_UPGRADE.md` records completed repairs.

<!-- verification -->

MIT. See `LICENSE`.

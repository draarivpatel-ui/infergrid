# InferGrid Devpost submission

## Inspiration

Serving capacity is often discovered too late. A model can look affordable on paper, then fail when weights, KV cache, activation space, runtime overhead and parallelism are combined on real hardware. InferGrid started from a simple need: make the memory budget visible before a serving plan is committed.

## What it does

InferGrid is an offline browser workbench for open weight text model serving. It calculates per-GPU weight memory, KV cache, activation and runtime allowances for a selected architecture and parallel layout. It estimates prefill and decode behavior from memory bandwidth, compute throughput and communication assumptions, routes seeded synthetic requests across pools, and compares five serving strategies on one scenario. It also sweeps hardware layouts, precision, context length, configuration and concurrency, then exports configuration templates with explicit placeholders.

The hero now frames the capacity problem in one sentence and includes a 1-click Run 30s Judge Demo button. The demo loads a 64 sequence long-context KV cliff, recomputes the memory footprint and roofline in the live workbench, replays the matching burst through the Pareto pool router, and presents a verdict card with exact free HBM, the number of sequences over the cliff, router TTFT improvement and removed KV preemptions.

The serving lab can export a deterministic capacity brief as JSON, CSV or Markdown. The brief carries an unkeyed SHA-256 digest for tamper detection, and a strict `#ig=` bookmark restores a normalized scenario.

## How we built it

The project is plain HTML, CSS and JavaScript with no package dependency. The analytical engine, serving comparator, renderer and controller are separated so the Node tests exercise the same functions used by the page. Fonts are self hosted, generated listeners bind loopback by default, and endpoint probing is optional.

Devin, an artificial intelligence coding assistant, helped prepare the submission narrative and copy edits under human direction.

## Challenges

The hardest part was keeping the math honest without implying a measured cluster benchmark. Pipeline stages do not all carry the same weight memory, embeddings belong on end stages, and ceiling division changes per-device capacity. Small precision, context and utilization changes can alter the result, so every figure needs a visible assumption. Exports also had to be useful without pretending that a placeholder checkpoint or runtime image is deployable.

Security and sharing were a second challenge. Bookmark decoding rejects unknown or out-of-range fields, CSV cells are escaped against formula injection, and the digest is presented as tamper detection rather than a signature.

## Accomplishments

InferGrid turns a hidden capacity problem into a readable memory diagram, roofline chart, router comparison and serving audit in one static page. It runs without a key or server, includes an in-page self-test panel, and keeps architecture codenames, synthetic traffic, placeholder exports and probe limits clearly labeled. The project does not claim a current cluster benchmark or a real deployment.

## What we learned

Capacity planning is dominated by interactions. Weight precision alone does not decide fit, because KV cache growth, pipeline imbalance, activation allowances and runtime overhead can consume the apparent savings. We also learned that honest labels are part of the interface: a planner is more useful when the reader can tell which numbers are analytical estimates, which inputs are assumptions and which outputs are only templates.

## What's next

Next steps are calibration against user-supplied endpoint measurements, more reference architecture and hardware shapes, richer comparison exports and clearer side-by-side scenario review. Any measured result should enter only as user-supplied evidence, with the analytical estimate kept separate.

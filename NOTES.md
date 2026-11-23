# Implementation notes

This workbench uses neutral reference architecture fixtures. Codenames and placeholder repository paths are not evidence that a trained checkpoint exists. Parameter totals are derived from the listed shapes and checked against nominal fixture targets.

The Harbor fixture retains the shape from Table 1 of the technical report at https://arxiv.org/abs/2406.11704 . Other presets are deterministic examples. Hardware rates are reference inputs; monetary rates are illustrative and editable.

Renames must preserve URLs and runtime command flags. The export tests check actual generated commands, and labels must describe the normalized values used by the engine.

The serving lab reuses the engine footprint and roofline path for every strategy row. Speculative decoding applies a fixed illustrative draft cost and acceptance estimate, continuous batching derives its resident batch from the KV pool, and paged KV demand is exact token level rather than block rounded. The audit digest is computed once per scenario state and shared by the on page line, the JSON, the CSV and the Markdown so the values cannot diverge.

The existing video predates this repair and is not verification of the current staged interface. Use README.md and DEVPOST_UPGRADE.md for the current implementation and limitations.

# Model and engine benchmarks

Save a shareable infographic and its numeric receipt whenever testing a model with an engine in this workspace. The worker and Inkling screen do this automatically. For standalone runs, use the same `benchmark_card.py` renderer and link both files from the run report.

Split large benchmark results into focused infographics. Use a short overview card and separate detail cards by checkpoint, allocated context window, or metric, whichever keeps the comparisons readable. Keep directly comparable configurations together where they fit. Give each card its own numeric receipt and link all cards and receipts from the run report.

For text performance runs, follow the context and timing method in the README. Put engine and draft configurations in columns, measured input lengths in rows, and show sample counts. Distinguish the allocated window from the populated context. Use the available evidence for shorter compatibility tests. Preserve missing cells, errors and differing weights in the report.

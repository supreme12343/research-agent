# Research Agent

Planner → researcher → writer pipeline. Decomposes a topic into sub-questions, scores built-in sample notes (or your notes file) by keyword relevance + credibility, and prints a structured brief with coverage gaps.

Std-only Rust (edition 2021), no external crates, no network, no API keys.
Deterministic offline mock-AI logic: the agent roles are rule-based
stand-ins behind the same interfaces a real LLM backend would use.

## Run

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo run -- local llm privacy laptop
cargo run -- --file notes.txt rust cli tools  # blocks separated by blank lines; first line = title
cargo test
```

## Design

`plan()` templates sub-questions, `score_source()` blends 0.75·relevance + 0.25·credibility, `coverage()` flags unanswered questions, `render()` writes the brief. Pure functions, unit-tested.

## Plugging in a real LLM later

Keep the pipeline/roles and data types; replace the deterministic core:
swap the planner/scorer/rule functions for calls to a chat-completions
endpoint (prompt = role instructions + the same structured input, parse
JSON back into the same structs), add an HTTP client crate (e.g. `ureq`)
and read the API key from an environment variable. The CLI, rendering,
and tests around parsing/scoring stay unchanged; add a `--mock` flag to
keep the offline behaviour for tests and demos.

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).

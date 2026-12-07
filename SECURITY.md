# Reporting a security issue

Use the repository's private security advisory form when enabled. Contact hello@brasszero.org when a private report is needed before the form is available. Include the affected version and reproduction details. Keep secrets, private game records and model artifacts out of public issues.

## Load only model files you trust

The training runtime pins PyTorch 2.2.2. In that version a crafted weights file can run code on your computer even when it is loaded with `torch.load(..., weights_only=True)`, which the policy loader uses. See [CVE-2025-32434](https://github.com/advisories/GHSA-53q9-r3pm-6pq6) and [CVE-2026-24747](https://github.com/advisories/GHSA-63cw-57p8-fm3p).

- Load checkpoints only from sources you trust, such as this project's GitHub releases and the `brasszero` organization on Hugging Face.
- The checksums inside a checkpoint folder detect damage and mismatches. They do not show who made the files.
- Full training checkpoints (`controller.pt` and `optimizer.pt`) are loaded with `weights_only=False` and can run code by design. Never resume training from files someone else sent you unless you trust them completely.

A newer PyTorch changes the frozen training runtime and needs compatibility testing with the preserved checkpoints. That upgrade is not done yet.

## Frozen native dependency review

### serde_json 1.0.154 (temporary exceptions, 7 December 2026)

Two advisories published on 7 December 2026 apply to the locked `serde_json` 1.0.154. The fix is in 1.0.157, but `Cargo.lock` is part of the engine fingerprint, so updating it makes the loader reject every existing policy. Until a versioned compatibility path exists, `deny.toml` ignores both:

- [RUSTSEC-2026-0649](https://rustsec.org/advisories/RUSTSEC-2026-0649.html) needs `RawValue`. The `raw_value` feature is not enabled and no source in this repository uses the type.
- [RUSTSEC-2026-0650](https://rustsec.org/advisories/RUSTSEC-2026-0650.html) is a stack overflow (denial of service) when crafted input is parsed into `serde_json::Value`. **This one is reachable:** the `Observation.from_json` binding parses its argument that way. No code in this repository outside tests calls it. Do not pass it text from a source you do not trust.

Remove both exceptions when `serde_json` is updated.

### PyO3 0.28.3

PyO3 0.28.3 is part of the byte-identified dependency graph for the current policy and replay format. Two advisories apply to the dependency version. The Rust extension neither calls list/tuple iterators' `nth` or `nth_back` methods nor constructs a `PyCFunction` with `new_closure`. It registers static classes and a static `#[pyfunction]`. The supported inference runtimes use standard GIL-enabled CPython. The two exact exceptions in `deny.toml` are scoped by a CI check over the binding manifest, all its Rust sources and the entire locked graph. Any changed input requires reassessment. Apart from these and the `serde_json` exceptions above, all advisories remain enabled. A migration to patched PyO3 requires versioned compatibility testing with the preserved artifacts.

The review covers [RUSTSEC-2026-0176](https://rustsec.org/advisories/RUSTSEC-2026-0176.html) and [RUSTSEC-2026-0177](https://rustsec.org/advisories/RUSTSEC-2026-0177.html). Reassess at every binding, lockfile, native configuration or supported interpreter change, and before the next tagged release. PyO3 0.29.0 or later contains upstream fixes.

Reviewed on 27 November 2026 for version 0.1.0: the locked graph and binding sources match the audited digest, the binding sources contain no `PyList`, `PyTuple` or `PyCFunction` use, `brass_py` is the only dependent of PyO3, and `cargo deny check advisories licenses` passed with only these two exceptions configured. Both exceptions are retained.

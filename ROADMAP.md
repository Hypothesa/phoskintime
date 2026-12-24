# Roadmap

Guiding principle (owner, DECISIONS_IO 0): PhosKinTime is meant to be agnostic to data, disease and condition. Its
core is the models, the solver and the optimiser. Every study-specific fact (files, identifiers, time points, value
kind, reference, conditions) enters through the inputs, never as a constant in the code.

## Open goals

Each goal has a GitHub issue with its specification. Released work is listed in `CHANGELOG.md`.

| goal | issue |
|---|---|
| A declared per-TF drive (`[[inputs]] id = "tf_drive"`, proposed by TFOpt; owner decision 2026-12-24); next after v0.8.0 | [TFOpt#31](https://github.com/bibymaths/TFOpt/issues/31), [#87](https://github.com/bibymaths/phoskintime/issues/87) task 4 |
| Tier 2: T2.1 (log-log drive) and T2.2's drive knot corrections; T2.2's GP route, T2.3 and T2.4 are in v0.8.0 | [#83](https://github.com/bibymaths/phoskintime/issues/83) |
| New data per the experiment-design report: the candidates come from `[analysis.design]` since v0.8.0; the report on a study and the lab's decision remain | [#84](https://github.com/bibymaths/phoskintime/issues/84) |
| Items marked "later": SQUAREM, N34, the two KinOpt β drives, V15 | [#85](https://github.com/bibymaths/phoskintime/issues/85) |
| Kinase → TF phosphosite edges, TFs as substrates: task 4, a data decision for TFs without a measured site; task 1 is [ptmweave#22](https://github.com/bibymaths/ptmweave/issues/22) | [#87](https://github.com/bibymaths/phoskintime/issues/87) |
| `phoskintime-core`, a Rust library for the fitting and uncertainty numerics: a proposal with acceptance gates | [#110](https://github.com/bibymaths/phoskintime/issues/110) |

Closed goals: the S7 input refactor (#79) and multi-condition fits (#82) in v0.7.1, the TF protein constraints
(#86); not planned: NV2 (#80) and the native backends (#81). The phase plan up to v0.7.0 is in this file as released
in v0.8.0 (`git show v0.8.0:ROADMAP.md`).

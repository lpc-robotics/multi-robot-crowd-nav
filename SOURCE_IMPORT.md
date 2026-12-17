# Source import

Source workspace: `/home/lpc/workspace/arena5_multi_ws`.
Current source branch: `feature/expressive-psychology-20261105`.
Last full platform import: `4db438ad59f3d0287688cc3923a1849c69844ad3`.
Full platform synchronization: 2026-11-06 (Asia/Shanghai).
Module II v8 update: `e1a1dc5d1718d4cff396d5241de30778ad544b0c`, 2026-12-15 (Asia/Shanghai).
Initial snapshot: `f330dfcd29c6a1f711e3f091798e36852fac742d`, 2026-09-30.

This independent repository publishes the tracked core source from the full platform import:
all eleven ROS packages, configuration, tests, build/run/validation scripts,
baseline manifests, documentation, and compact historical evidence.

The README is rewritten for this repository. Repository contribution rules and
additional generated-file ignore patterns are added. All imported `src/`,
`scripts/`, and `config/` files retain their bytes and executable modes, except
seven generated notebook checkpoint files excluded from version control.

This repository starts with one owner-authored snapshot commit. Subsequent
source updates are imported onto that history; the independent development
ancestry remains in the original archive. Original source commit references in
historical evidence refer to that archive, not this repository.

Generated build/install trees, logs, NvStreamer traces, caches, binary releases,
full backups, external environments and NVIDIA installations are excluded.
The stable Arena5 underlay remains an external dependency. Historical validation
claims remain tied to their original source hashes and scenario scopes.

## 2026-10-07 update

Imported source commits (all authored by the repository owner):

| Original source commit | Change |
|---|---|
| `0d31e7c` | Decouple physical near repulsion from psychology modifiers |
| `45dbbad` | Configurable pair-wise human–robot social-force FOV |
| `cd0ab07` | Assessment, validation evidence, and complete recovery documentation |

All tracked source, configuration, scripts, documentation, and evidence match
the current source tip except this repository's README, ignore rules and added
publication metadata. The then-untracked `command.txt` was excluded as a command
transcript. The new validation `.log` files are compact committed test/build
records; generated runtime logs remain excluded.

The evidence manifest includes an installed server binary hash from the
original validation host. That binary is not committed; rebuild it locally.
The original baseline tag is not imported. For the force-scan replay in this
repository, pass `--baseline-ref 5c0bfe86b7d9254f09b9ea92535b924f25e5d2a3`.
Its core source matches the original `f330dfc` baseline. Historical backup
paths and restore records in `docs/RECOVERY.md` remain references to the original
development host and are not a full-workspace backup bundled in this repository.

Publication rechecks in this independent repository: 7 overlay packages rebuilt,
30 underlay checks, 72 scenario checks, 8 HuNav configuration checks, 40 Python
tests, 21 C++ tests, 5 LightSFM file hashes, and 120 CPU trajectory trials passed.
The 303 unchanged imported files matched the source tip in content and mode;
34 committed near/FOV evidence hashes matched their manifest. No new Isaac/GPU
simulation was run for this synchronization.

## 2026-10-14 update

Imported the tracked snapshot at `b1829039da31357c5df0e9cd15728b1d383b6852`, including:

| Original source commit | Change |
|---|---|
| `1301b05` | Preserve the validated multi-goal implementation and evidence |
| `e422603` | Robot-driven dual-SIS psychology, task-return avoidance and documentation |
| `b182903` | Regression evidence and 30-minute actual Isaac acceptance |

This update is a new owner-authored commit on the existing independent `main`
history. It does not merge the development repository's ancestry or alter that
workspace. All existing reachable commit authors and committers were audited.

419 imported files match the source snapshot byte-for-byte and retain their
executable modes. Repository-specific README, ignore rules, AGENTS.md and this
import record are retained or updated separately. Seven generated notebook
checkpoint files remain excluded. Seventeen newly imported `.log` files are
excluded from publication; the original copies and recorded hashes remain in
the development workspace. Existing historical evidence is preserved. The now
tracked `command.txt` is included with simple manual and automatic launch commands.

Publication rechecks in this repository passed: 7 overlay packages rebuilt,
116 Python tests, 29 C++ tests, 95 scenario checks, 8 HuNav configuration checks,
30 underlay checks, environment reentry and 5 LightSFM hashes. The six reports
referenced by the original psychology acceptance record match their recorded
hashes. See [publication.json](evidence/publication_20261014/publication.json)
for imported-file hashes and local build/validation log hashes.

No Isaac/GPU simulation was rerun for this publication. The original 30-minute
result belongs to the development workspace's recorded source hash, configuration
and runtime profile. Excluding notebook checkpoints changes the aggregate source
inventory hash even though the imported runtime code is identical. Do not rewrite
the historical acceptance record or rerun its finalizer merely to relabel this
publication as a new GPU-validated release. Absolute paths and original commit
IDs inside historical evidence refer to the development host; raw high-frequency
traces, build products, runtime logs and full backups are not bundled here.


## 2026-10-26 update

Imported the current tracked source snapshot at `f170bc72a90aeec44621f816551bb6b656f93cd3` on the existing independent main history.
It includes coherent-clock-stall recovery with fresh-command gating, reliable process-group cleanup,
GPU-local CPU placement and diagnostics, detailed psychology model documentation, and independent
six-person/eight-person multi-goal psychology scenarios. Runtime source, configuration and scripts
retain their original bytes and executable modes. Repository-specific README, ignore rules, AGENTS.md,
SOURCE_IMPORT.md and previous publication records are maintained separately. Generated logs, traces,
notebook checkpoints, build products, caches and credentials are excluded from publication.

The source workspace's six-person visual-runtime recovery and eight-person GPU reports are imported
unchanged and retain their original source hashes and test conditions. No new Isaac/GPU simulation is
performed for this publication. Local rebuild/recheck results and the imported-file inventory are
recorded in `evidence/publication_20261026/publication.json`.


## 2026-10-29 V2 update

Source snapshot: `b5d931cc01af2ae6e7ba9c33685a2afaef2a80d3`, branch `feature/dynamic-psychology-v2`,
local source acceptance tag `validated-dynamic-psychology-v2-20261029`.
The independent publication ancestry and prior evidence are preserved.

V2 adds the fourteen-person scene, psychology immunity and static-obstacle response,
transactional surprised observation, bounded moving-front playful occupancy and task return,
a 137-entry parameter registry, and auditable observations/events/latent data exchange.
The six/eight-person V1 scenarios remain available. Runtime files keep their original bytes and modes.
Repository README, ignore rules and publication metadata are maintained separately.

Generated launch logs, notebook checkpoints and high-frequency traces are excluded; their paths and
hashes are listed in this publication inventory. The full raw experiment data remains in the original
workspace, as documented in the V2 evidence index. Failure reports, three-seed acceptance records and
the independently scoped disabled-playful control remain unchanged. Original runtime validation used
source `7cffd0e`; the final source snapshot also contains data-export and analysis fixes. The existing
equivalence report states that distinction. No new GPU acceptance is claimed for this publication.
Rebuild, offline-check, parameter-registry and imported-file verification results are recorded in
`evidence/publication_20261029/publication.json`.


## 2026-11-02 psychology visualization update

Source snapshot: `86db90a34835d519c24a24044412ffe0dee66a0a`, branch `feature/crowd-visualization`.
Functional/documentation tip `39cc239` is followed by a local owner-authored commit preserving the
user's two launch-command edits enabling both visualization switches. The published runtime code
remains byte-identical to the current source workspace. Prior independent main history and evidence
are retained; the development ancestry is not merged into this repository.

The update adds arena_crowd_visualization and arena_crowd_visualization_msgs, optional Isaac SceneView
labels/arrows, Foxglove layout, simulation-stamped actual/core/psychology/stimulus outputs, recording
and playback guidance, and compatibility/performance/failure records. Display is opt-in and read-only;
model latent states are not measured human emotion. Actual/core/stimulus samples keep their own stamps.

Historical 10-minute stationary-robot checks and recovery/compatibility tests retain their scope.
The final visualization source's 30-minute moving-robot gate did not pass and the no-display baseline
was not ready; no RTF degradation claim is established. The full performance matrix is not marked
passed. These limits and original failure records are retained unchanged. No new GPU simulation is
performed for this publication. Repository rebuild/offline checks and imported hashes/modes are
recorded in `evidence/publication_20261102/publication.json`.

Generated logs, raw high-frequency traces, bags, build/install trees, caches, notebook checkpoints,
external environments and credentials remain excluded. Original raw artifacts stay on the development
host and their inventories/hashes remain in evidence. Repository README, ignore rules, AGENTS.md and
publication metadata are maintained separately from imported source files.


## 2026-11-06 expressive psychology and specialist update

Source snapshot `4db438ad59f3d0287688cc3923a1849c69844ad3`, branch `feature/expressive-psychology-20261105`.
Imported tracked runtime source, scenarios, parameters, tests, documentation, compact actual-run reports,
failed-trial records and inventories. Untracked research/reference/figure materials remain local.
Generated raw logs/traces, recordings, caches, builds, notebook checkpoints and credentials are excluded.
All imported bytes and executable modes are checked. Independent publication history is preserved.

The update includes bounded intrusive/considerate/body-FOV SCARED experiments, isolated immune/static/playful
scenarios, observed-clearance outcomes separated from crowd-model validity, 10-second playful occupancy,
motion/TTC-aware playful fear, and bounded attention. The existing fourteen-person filename still ends
in _nav2.yaml, but its current configuration is a two-robot EXTERNAL velocity sequence and does not start
Nav2/DWB motion control. Legacy V1 and original V2 configuration files remain available.

Expressive GPU records were made on source `6092b25`; the current source's runtime src/scripts/config
files match that recorded version. Existing fourteen-person and two-person actual demonstrations retain
their short, single-seed scope. Earlier specialist immune health failures, visualization longrun failures,
and incomplete performance baselines remain recorded as such. Default robot-clearance policy is now
record for crowd-response experiments, while strict is retained and old strict reports remain unchanged.
No new GPU simulation is run for publication. Rebuild, regression, registry and hash checks are recorded
in `evidence/publication_20261106/publication.json`.

## 2026-12-15 · Module II v8

Imported the tracked `module2_v8/` tree and the fixed-size peer message with its
CMake registration from source commit `e1a1dc5d1718d4cff396d5241de30778ad544b0c`.
These files keep the source bytes and modes. The [runtime guide](module2_v8/README.md)
describes the isolated entry points, model weights, tests and required LiDAR inputs.
The default platform launch is unchanged. This is a selective import onto the
independent publication history. Training data, build products, logs, credentials
and the source repository's development history are excluded. Publication does
not establish GPU, navigation safety or closed-loop control acceptance.

## 2026-12-17 · Module III v1

Source snapshot `3c7419cb44986591e4ae1d0c5e3be7f1316e7394` from
`arena5_module3_ws`. The [isolated package](module3_v1/README.md) preserves
the field implementation, tests, models, and original Module III JSON, CSV
and figure. The loader uses a locally built C++ kernel. The replay script
uses relative paths, accepts an external R4 directory and checks sample counts.
The [report](module3_v1/evidence/RESULT.md) describes retrospective corridor
selection and the limits of the comparison. Raw R4 data, Module IV, runtime
logs, compiled libraries and independent development history are excluded.
This CPU evaluation does not establish GPU or closed-loop navigation acceptance.

# Changelog

All notable changes to the TLabel project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Entries before 0.26.0 are written in Chinese; from 0.26.0 onward, entries are in English to match the conventions of the GitHub community.

## [0.28.0] - 2026-12-13

**The flat LeRobot export was still speaking V2.** `info.features` declared
`SCHEMA_V2_FIELD_NAMES`, so every exported dataset carried three columns V3
had already retired — and was missing the one field V3 renamed to be correct.

### Breaking Changes

**Affected:** anything that reads `observation.tactile` from a dataset
produced by `tlabeldata_to_lerobot` or `create_lerobot_dataset`.

- **Column count drops from 14 to 12.** `force_magnitude` is renamed
  `normal_force` (TL-4.4-1); `confidence` and `compliance_level` are no
  longer written (TL-6.5).
- **Migrate by name, not by index.** Code that reads the feature by index
  must switch to `features["observation.tactile"]["names"]`. Code that reads
  by name only needs to rename `force_magnitude` → `normal_force`.
- **Need the old layout?** Pass `schema_version="v2"` to either export
  function. The default is `"v3"`; an unknown value raises `ValueError`
  instead of falling back silently.

### Changed

- `info.features["observation.tactile"]` gains `tlabel_schema_version`
  (`"v3"` / `"v2"`), and `info["channels"]` is now ordered by the same set.

### Why the two deprecated columns had to go

A float32 column cannot hold `null`, so a retired field can only be written
as a constant. `confidence` was always `1.0`, which a downstream reader
takes to mean "fully trusted annotation"; `compliance_level` was always
`1.0`, which reads as "L1 conformant". The first is an inflated quality
signal, the second is a conformance certificate the producer issues to
itself — the exact pattern V3 exists to eliminate.

### Fixed

- **`normal_force` would have read as `0.0` everywhere.** The value lives on
  `TLabelSchemaV2.force_magnitude` (see `V2_TO_V3_FIELD`), so a naive rename
  of the column list would `getattr` a missing attribute and fill the whole
  column with zeros — silently, and without a single error. `_read_field()`
  now resolves the V3 name to the V2 attribute, and falls back to the literal
  name for dict input.
- **Write-back guessed the column order instead of reading it.**
  `tlabel_to_lerobot` hardcoded `SCHEMA_V2_FIELD_NAMES` when given a
  `TLabelData`. Writing 12 V3 columns into a dataset that declared 14 V2
  columns shifts every value by a slot, and parquet reports nothing. It now
  reads `meta/info.json` first, then the source annotation, then falls back
  to V3.0.

### Added

- `V3_EXPORT_FIELDS`, `V3_FIELD_ALIAS`, `encode_v3_frame()` in
  `converters/_encoding.py`.
- 6 tests in `tests/unit/test_lerobot_channels.py::TestV3Layout` locking the
  column set, the `normal_force` value path, shape/names agreement, the
  `"v2"` fallback, and write-back layout resolution.

## [0.27.0] - 2026-12-12

**The flat LeRobot export lost the difference between "measured zero" and
"not measured".** A float32 feature cannot hold `null`, so every absent
tactile field was written as `0.0`, and nothing downstream could tell a
genuine zero reading from a field the producer never emitted. V3 JSON keeps
that distinction in `field_status`; the flat path dropped it silently.

### Added

- **`info["channels"]` declares per-channel provenance.** Fourteen entries of
  `{name, unit, source}`, ordered as `SCHEMA_V2_FIELD_NAMES`, written by both
  export paths (`tlabeldata_to_lerobot` create and `tlabel_to_lerobot`
  write-back). `features["observation.tactile"]["channels_ref"] = "channels"`
  points at it, and the same feature entry now carries `names`.
- **`build_channels()` in `converters/_encoding.py`** computes `source` per
  channel: `measured` (the column is a direct measurement), `derived` (a
  transform was applied — L2 norm of a vector, enum to index, annotation
  confidence), `unavailable` (capability declared false, or no valid value in
  any frame). `unit` follows UCUM via the `UNITS` table in `v3/schema.py`.
- 16 tests in `tests/unit/test_lerobot_channels.py`.

### Fixed

- **`lerobot.py`: `NameError` in the `TLabelData` branch.** `tlabel_to_lerobot`
  referenced `SCHEMA_V2_FIELD_NAMES` without importing it. The branch had no
  test coverage, so the defect shipped latent and surfaced the moment the
  write-back path was exercised.

### Known limitation

Channel-level declaration cannot answer a per-frame question. "Why is frame
300 zero?" still needs the six-state `field_status` that only V3 JSON keeps.
This release says whether a column can be trusted; it does not say why a
single frame reads what it reads.

## [0.26.3] - 2026-12-11

**`sharpadex`: v3.0 datasets were silently mis-exported, and `export
--episode-index` was never passed to any adapter.** Both defects were found
while running the adapter against the real SharpaDex-v1.0 release (12
episodes, 12,262 frames); the 0.26.2 suite stayed green through both.

### Fixed

- **`export --episode-index N` exported episode 0.** `cmd_export` called
  `adapter.load(args.input)` and only copied `episode_index` into the export
  metadata, so the flag never reached the adapter. Three adapters
  (`daimon_dataset`, `grabette`, `sharpadex`) take an `episode_index`
  parameter; for them the flag was a no-op that reported success. The
  parameter is now forwarded when the adapter's signature accepts it
  (`episode_index` by name, or a `**kwargs` catch-all). The check uses
  `inspect.signature` rather than `try/except TypeError`, because the latter
  also swallows genuine `TypeError`s raised inside the adapter and then
  re-runs it with default arguments, turning a real failure into a
  plausible-looking wrong result.
- **`sharpadex`: no row filtering in v3.0 merged parquet.** A v3.0 chunk
  stores several episodes in one `file-XXX.parquet`, distinguished only by
  the `episode_index` column. The adapter located the video and meta entry by
  `episode_index` but iterated every row, so all 12,262 frames of the season
  came out as episode 0 — 11 timestamp regressions under TL-9.7-3. Rows are
  now filtered against the `episode_index` column.
- **`sharpadex`: `episode_index` was used as `file_index`.** In v3.0 the
  episode-to-file mapping lives in `meta/episodes/`, and many episodes share
  one video file. Episode 1 looked for `file-001.mp4`, found nothing, and
  degraded to "no video" without raising — episodes 1-11 silently lost every
  video channel.
- **`sharpadex`: hard-coded 5x2 tactile video tiling.** The 10-finger layout
  was assumed as 5 columns x 2 rows at a fixed 240x240 per cell. Tile
  geometry is now derived from the video frame size and a configurable
  preference list, so a release with a different grid or a missing
  `tactile_raw` stream no longer produces shifted crops.
- **`sharpadex`: elastomer deformation measured but not reported.** Per
  TL-6.4-2 the deformation of the sensor's own elastomer must be recorded in
  `sensor_specific` when measured. It was computed for contact detection and
  then dropped. Now emitted as `elastomer_deformation_area_ratio` and
  `elastomer_contact_centroid_normalized` (both normalised, not mm — TL-5.2-7
  keeps pixel-derived quantities out of the core fields).

### Added

- `tests/test_cli_episode_index.py` — five tests pinning the `episode_index`
  passthrough: forwarded when the signature accepts it, skipped silently when
  it does not, forwarded through `**kwargs`, and *not* retried on a `TypeError`
  raised inside the adapter.
- `tests/test_adapter_sharpadex.py` — the fixture can now build a real v3.0
  layout (several episodes merged into `file-000.parquet` plus
  `meta/episodes/`), and two tests cover row filtering and the
  `file_index`-based video map. Five of the seven new tests fail against
  0.26.2; the other two pin behaviour that was already correct
  (`--episode-index` defaults to `None`, and an adapter whose signature
  matches neither `episode_index` nor `**kwargs` is left untouched).

## [0.26.2] - 2026-12-09

**Eight adapter defects fixed. Six were on the `load()` path: four made the
adapter crash on every call, two fabricated data. All of them passed the 0.26.1
suite because it only exercised `extract_schema(dict)` — `load(path)` was never
run in CI for 14 of the 17 registered adapters.**

### Fixed
- **`ycb_slide`: `UnboundLocalError` on every `load()`** — `_image_ok` was read
  13 lines before its assignment, in both `_load_real` and `_load_sim`.
- **`gelsight`: `NameError` on every `load()`** — `centroid_x` / `centroid_y`
  are locals of `extract_schema()` but were used bare inside `load()`.
- **`daimon_dm_tac`: `NameError` in `stream_frames()`** — `cv2` was imported in
  `connect()` and `load()`, but not in the streaming method.
- **`paxini_dataset`: zero-filled tactile fallback** — missing tactile data was
  replaced with `np.zeros((1, N))`, inventing zero-pressure readings. The
  one-frame array also raised `IndexError` at frame 2 against four timestamps.
  A missing hand is now `None` and excluded from region extraction; both hands
  missing raises.
- **`tashan_ts_f_a`: non-monotonic timestamps** — left and right hands each
  subtracted their own `ts[0]` before concatenation, so right-hand timestamps
  jumped back to the left-hand origin (violates TL-9.7-3), and `frame_idx`
  repeated across hands. Both hands now share one origin, frames are merged by
  timestamp with a stable sort, and `frame_idx` is renumbered.
- **`ycb_slide`: unreachable `slip_event` capability** — the proxy
  `var(arctan2(gy, gx)) / 100` has an upper bound of `pi^2/100 ~ 0.0987`
  against a 0.5 threshold, so the field was always `False`. The capability is
  off and the field is `null`; the proxy stays in `sensor_specific` labelled as
  an image-gradient statistic.
- **`gelsight`: same unreachable `slip_event` proxy** — replaced with the
  dataset's own `slip_label`, which was previously only copied into
  `sensor_specific`. Provenance is now `externally_supplied`.
- **`ycb_slide`: wrong `contact` provenance** — declared as
  `externally_supplied` from `ycb_slide/is_contact`, a channel the dataset does
  not provide. The value comes from `_detect_contact_from_image()`; now
  `derived_measurement` with method id and parameters.
- **`ycb_slide`: `capabilities.confidence` dropped** — `confidence` is in
  `DEPRECATED_FIELDS` and always exports as `null`, so claiming the capability
  contradicted the artifact.
- **Version drift** — `VERSION` was stuck at `0.25.3`, and `_version.py` had
  `__version__ = "0.26.1"` next to `version = "0.26.0"`. All three locations
  now agree.

### Added
- **`load()` contract tests for all 17 adapters** —
  `tests/unit/test_adapter_load_contract.py`: 14 minimal fixtures that need no
  real datasets. Each asserts the baseline contract only: non-empty frames,
  `timestamp_s` non-decreasing, `frame_idx` monotonic.
- **`release_gate.py --adapters`** — every registered adapter must have a
  `load()` test that actually runs in CI, and those tests must pass. Whole-file
  `pytest.mark.skipif` suites do not count: the real-data tests skip in CI and
  would otherwise prove nothing. `paxini_px6d` is exempt, its `load()` raises
  `NotImplementedError`.

## [0.26.1] - 2026-12-09

**Fixes a broken 0.26.0 build artifact. 0.26.0 is yanked on PyPI — use 0.26.1.**

The 0.26.0 wheel and sdist shipped three source files padded with NUL bytes:
`tlabel/scenarios/__init__.py` (fully zeroed), `tlabel/quality/scorer.py`, and
`tlabel/viewer/batch_panel.py`. `import tlabel` still worked, but
`tlabel template list` died with `SyntaxError: source code string cannot
contain null bytes`. The source tree in git was always correct — only the
distribution was corrupted.

### Fixed
- **Builds now stage from `git archive` on local disk**: running
  `python3 -m build` directly against the cloud-synced working directory
  occasionally read partially-zeroed source files through the FUSE mount, and
  setuptools copied those bytes into the distribution unchanged. The build now
  exports a clean tree with `git archive` first and builds there.
- **`scripts/release_gate.py` checks content integrity**: the gate previously
  verified only the file whitelist, so a wheel with corrupted contents passed
  without complaint. It now fails on any NUL byte in a `.py` file and on any
  byte mismatch between the wheel and the source tree.

## [0.26.0] - 2026-12-09

**V3.0 lands: JSON becomes the sole export path, the V2 `json` / `csv` / `hdf5` exporters are removed, and the LeRobot v3.0 reader is rebuilt from scratch. BREAKING.**

In v0.25.x two structures coexisted: `.v3.json` wrote V3, `.json` wrote V2, and `-f csv` / `-f hdf5` opened two more exits. One dataset could be written in four different structures, and a downstream consumer had to open the file to find out which one it got — exactly the problem a standard is supposed to remove.

Spec clause TL-10.1-1 already designates JSON as the normative encoding. This release collapses the exits to one: every format argument ends up writing V3-spec JSON.

Alongside the export change, the LeRobot v3.0 read path was rebuilt as a standalone module (`tlabel/converters/lerobot_v3.py`), and DataDex-style multi-finger datasets are now split into per-instance streams per TL-9.6.

### Breaking Changes

- **`export_data()` only emits V3**: `format="csv"` / `"hdf5"` / `"h5"` now raise `ValueError` explicitly rather than silently writing JSON. Silent downgrade is the worst kind — the file is named `x.csv`, the content is JSON, and the downstream CSV parser only blows up after reading a line starting with `{`, far from the actual point of failure.
- **Suffix no longer selects the structure**: both `.json` and `.v3.json` write V3. Previously the suffix decided.
- **Registry drops the `json` / `csv` / `hdf5` exporters**; `v3` / `ftp1` / `lerobot` / `lerobot_writeback` / `rlds` / `ros2` remain.
- **`tlabel export -f` defaults to `v3`**.
- **Panel export buttons**: the CSV and HDF5 buttons are removed; the JSON button now downloads the V3 structure (previously it dumped the panel's internal V2 dict with a nested `schema_v2`).
- **`TLabelData.to_dict()` still returns the V2 structure** — it serves panel rendering and legacy code, not the export path. For V3 use `tlabel.v3.serialize.from_tlabel_data()`.
- **Per-frame adaptive normalisation removed** (see Fixed). Signals are now expressed in raw encoding levels, not 0-1. Any downstream code that assumed the `[0, 1]` range must switch to the fixed-scale constants.

### Added

**LeRobot v3.0 reader (`tlabel/converters/lerobot_v3.py`, 878 lines)**

- Meta parsing, video path resolution, PyAV probing, streaming FFV1 decode, and task-table reading, all independent of the adapter.
- `lerobot_v3.load_tasks()` handles both v3 layouts: native LeRobot keeps `task` as a plain column, Daimon stores the task string in the index.
- The Daimon adapter now delegates to this module instead of carrying its own decoder.

**Multi-instance support (TL-9.6)**

- `TLabelFrame.instance_id` (frame-level) and `TLabelData.instances` (dataset-level).
- Serialisation emits `instances` once at dataset level and `instance_id` per frame, with a consistency check that every frame's `instance_id` is declared.
- Video keys are parsed into `(modality, instance_id)` for both naming schemes:
  - DataClaw: `observation.deformation.gripperrighttactile` -> `("deformation", "gripperright")`
  - DataDex: `observation.deformation.cam_left_hand_indexFinger_tactile` -> `("deformation", "cam_left_hand_indexFinger")`
- DataDex's six finger positions x three modalities (18 streams) no longer overwrite each other — the old `{modality: path}` container kept only the last one.

**`contact_area` in `sensor_specific`**

- The contact-area ratio was already computed but only fed `contact_transition` and was then discarded, so downstream code could never see how much of the array was pressed. It is now emitted as a five-key structured entry (`daimon:contact_area_ratio_v3`), unit `"1"`.
- On the real Fold_the_towels data it is far more informative than `contact`: `contact` is `true` on roughly 580 of 584 frames for all six fingers (near-constant, no discriminative power), while the median `contact_area` ranges from 0.96% (index finger) to 9.15% (thumb) — a 9.5x spread.

**`TLabelData.provenance`**

- Dataset-level source declaration (TL-9.2-3). A different layer from `field_provenance`: the latter says how a field was produced, the former says how the dataset as a whole came to be.

**`tlabel export --provenance`**

- Form `type=direct_measurement,sensor_or_channel_id=gen3/0`; `input_refs` separated by `|`. Required fields for each of the five source types are listed in `--help`.

**`tlabel.core.capabilities.infer_capabilities_from_frames()`**

- Infers capabilities from frame content (extracted from `tlabel.demo`'s private implementation so adapters can share it).

**`_fill_core_capabilities()`**

- Fills in capability declarations for the 8 core fields during V3 export. TL-7.1-1 requires full declaration, but V2 capabilities are sparse — a single missing key fails the whole dataset at Structural. Values are read from the data (always `None` -> `False`, any value seen -> `True`), and what was filled is recorded in `notes`.

**`tlabel validate` supports V3**

- Detects `spec_version` and delegates to `tlabel.v3.validator.assess()`. Findings are grouped by `(outcome, code, clause)` and reported as "N occurrences, first example" — the same issue across hundreds of frames would otherwise drown out everything worth reading.

**Post-export hints**

- When provenance or coordinate frames are missing, the CLI says which clause will be reported and how to fix it, right after a successful export.

### Changed

- **Appendix A split into A-1 / A-2**: A-1 keeps the 7 core-field units (unchanged); A-2 is the extension unit set for `sensor_specific`, adding `kPa` (pressure) and `mm2` (area). Previously `sensor_specific` had no code for pressure or area, so it had to be tagged `"1"` per TL-9.5-6 with the real dimension buried in a free-text `definition` — machine-unreadable in practice.
- **TL-4.2-1 scope note added**: core-field units are fixed by field name and never written in the data; `sensor_specific` entries carry their own `unit` and are validated against A-2. Clause numbering and count unchanged.
- **A-2 inclusion rule documented**: a unit enters the table only if it actually appears in real data, has a UCUM standard code, and cannot be mistaken for another dimension. Non-physical quantities (`px`, `count`, `raw`) stay `"1"` per TL-9.5-6 and do not enter the table.
- **`UNIT_CODES` grows from 7 to 9**: `{"N","N.m","mm","mm/s","s","Cel","1"}` -> plus `"kPa"`, `"mm2"`. `KPa`, `mm2` written as `mm²`, and `px` are still rejected by `UNIT_UNKNOWN`.
- **`paxini_gen3` three keys switch to real units** (previously forced to `"1"` by the allow-list): `max_pressure_kpa` / `mean_pressure_kpa` -> `kPa`; `contact_area_mm2` -> `mm2`. The "Appendix A does not include it, so tag 1" workaround in the definitions is removed.

### Fixed

Five problems that **did not raise, did not throw, kept the frame count correct — and were still wrong**. None of them are visible from "the tests pass"; they only surface by reading the code against measured distributions.

- **Per-frame adaptive normalisation made frames incomparable (most severe)**: `_extract_ffv1_frames` took each plane's median as baseline and used the 99th percentile as the denominator for `gbrp16le`, and the in-frame maximum as the denominator for `gray16le`. Every frame was stretched to 0-1 independently, so noise in a no-contact frame was amplified to the same magnitude as a real contact frame, and `contact` drifted frame to frame. Measured on Daimon 320x240x3 `gbrp16le` over 400 frames: the per-frame median drifts only 23 levels (baseline estimation is reliable), while the max varies 30000-30122 and the count of pixels above `baseline+15` swings 0-47360. The problem was the moving denominator, not the baseline. `_to_signal()` now removes the baseline and applies **no scaling**, so the output is in encoding levels (1.0 = one 16-bit code level); downstream thresholds use fixed constants (`TACTILE_NOISE_STD=3.04`, `TACTILE_NOISE_GATE=15.2` at 5 sigma, `TACTILE_FULL_SCALE=65535.0`).
- **Optical flow was always zero**: `_compute_optical_flow_from_tactile` did `np.clip(frame, 0, 1) * 255`. With encoding-level signals, `clip(0, 1)` collapses the whole image to 1.0, x255 = all white, flow identically 0. Switched to a fixed gain `TACTILE_FLOW_GAIN`.
- **`task` was always `"unknown task"`**: `_load_tasks` hard-coded `df["vlm_hybrid_task"]`, a DM-DataClaw **v1.x** column name. Neither v3 layout uses it.
- **`object_deformation` silently inflated to millimetres**: `TLabelSchemaV2.from_tlabel_v1` has a generic fallback that maps `deformation_magnitude` into `object_deformation`. That path is for datasets that genuinely report millimetres; Daimon supplies an image-intensity RMS (dimensionless), which would be silently treated as mm. `extract_schema` now explicitly sets `schema.object_deformation = None`.
- **`raw_sensor_values` held derived values**: the derived RMS was being written into `raw_sensor_values`. Per TL-9.5-4 that container is for raw readings only (images, pressure matrices, voltages). Daimon's raw reading is an FFV1 video stream, not a scalar dict, so the field stays `None`.
- **`RMS = 0.0` was discarded as "not measured"**: the guard was `if _rms:`, and `0.0` is falsy. On real data frames 0 and 1 are pure baseline, so their RMS is exactly 0.0 and the whole `deformation_image_rms` entry was dropped. Per the missing-value trichotomy, `0.0` means "measured zero" and `None` means "not measured" — different facts. Changed to `is not None` on both code paths.
- **A bare `instance_id` string in `sensor_specific`**: `instance_id` is a frame-level field (TL-9.6-1); keeping a second copy was redundant and triggered `SENSOR_SPECIFIC_UNSTRUCTURED` (TL-9.5-3). Removed from `sensor_specific`, kept at frame level only.
- **`CENTROID_CONTACT_INCONSISTENT` false positive**: TL-5.2-7 explicitly allows a producer that cannot convert sensor pixels to millimetres to set `contact_centroid` to null and mark it `unsupported`. The validator still reported a warning when `status=unsupported`, penalising exactly the producers that followed the rule. It now only fires on `not_acquired`.
- **`depth.cam_third_view` misread as a seventh finger**: the modality splitter treated any `depth.*` video as a tactile stream, so the third-person depth camera became an extra instance with no tactile data. A depth stream now requires a `_tactile` suffix to count as a tactile channel.
- **`tlabel_format` adapter falsely declared `contact` as `false`**: old-format files carry 22-dimension-era capabilities (`has_image` / `dimensions`), which normalise to an empty set, so `setdefault("contact", False)` fired even though the frames clearly contain contact data. Exporting to V3 produced "declared false but a non-null value was supplied" (TL-7.3-1), and a downstream consumer filtering by caps would drop the entire column. Now inferred from frame content, only filling keys the file did not declare.
- **`validate` applied V2 rules to V3 files**: it reported entirely spurious errors (missing `schema_version`, missing `schema_v2`), making users think the file was broken.

### Known Limitations

- **V2 data cannot reach Extended on migration**: V2's `sensor_specific` holds bare scalars, so `migrate_dataset()` produces `SENSOR_SPECIFIC_UNSTRUCTURED` (TL-9.5-3) for every such entry and the dataset caps at Core. To reach Extended you must restructure those entries into the five-key form by hand; the migration tool does not attempt to guess units or definitions.
- **`migrate_dataset()` only reads the `schema_v2` key**: files from the 0.4.x era use a `tlabel_v2` key and raise `MigrationSourceUnsupported`. Files produced by 0.25.x use `schema_v2` and migrate fine.
- **V2 migration lacks coordinate frames**: V2 has no such concept, so `frames_of_reference` is empty and vector fields are reported as `FRAME_NOT_DECLARED` (TL-8.1-1, hard error). This **cannot be auto-filled** — `frame_type` / `handedness` / `reference_object` are physical facts about the sensor, and guessing wrong breaks every downstream coordinate transform. Declare them explicitly through the Python API.
- **`normalize_capabilities` only recognises V2 key names**: passing `normal_force` is silently dropped; you must pass `force_magnitude`. This is a genuine "V3 name does not get in" defect, to be fixed.
- **Video/parquet frame-count mismatch is silent**: LeRobot v3 writes 3265 video frames against `total_frames=3260` (one extra per episode at the tail). `load()` follows the parquet count and ignores the extra frames — safe, but no warning is emitted. The reverse (video shorter than parquet) reuses the last frame after `StopIteration`.

## [0.25.3] - 2026-12-02

**技术债清零：缺失值不再被静默填成 0.0，代理值不再冒充 SI 单位。BREAKING。**

两条同型错误贯穿全项目：一是把"没有这个值"写成 `0.0`（"测得零"），二是把
非 SI 的代理量填进 SI 单位字段。两者都让下游无法区分"没测到"和"测到零/测到
这个数"，而下游（统计摘要、事件判定、训练特征、质量评分）全都建立在这些
数字之上。

具体后果举例：一个不支持力测量的传感器，因为力值被填成 0.0，会被事件检测器
判为"抓握稳定"——凭空生成标签；滑移检测会因 `prev_total` 变成 0 而失效；
`describe()` 的均值被缺失帧拉低一半。这与我们批评 LeRobot `stats.json` 被
0.0 污染是同一类错误。

### Breaking Changes

- **`TLabelFrame.force_magnitude` 返回 `float | None`**：此前缺失时返回 `0.0`。
- **`_sv2_scalar()` 的 `missing` 参数改为必填**：调用方必须显式声明"字段缺失
  时返回什么"，不能依赖隐式的 `0.0` 默认值。21 个调用点全部显式声明：统计 /
  差分 / 事件判定传 `None` 并过滤，模型特征提取传 `0.0` 并注明是特征填充。
- **`_apply_cascade()` 在接触结束时把 `force_magnitude` / `object_deformation`
  置 `None`**：此前置 `0.0`，等于宣告"测得零力"。
- **六个适配器清除代理值，`compliance_level` 相应下调**：

  | Adapter | 原等级 | 新等级 | 原代理值 |
  |---|---|---|---|
  | `ycb_slide` | L2 | L1 | 背景减除图像强度 RMS → `force_magnitude` |
  | `vtouch` | L2 | L1 | 背景减除图像强度 RMS → `force_magnitude` |
  | `gelsight` | L2 | L1（无标定）/ L3（有标定） | 图像形变 RMS → `force_magnitude` |
  | `daimon_dataset` | L2/L3 | L1 | 形变 RMS × 100、夹爪开度 × 10 → `force_magnitude` |
  | `daimon_dm_tac` | L2 | L1 | 形变灰度图统计量 × 100 → `force_magnitude` |
  | `grabette` | L2 | L1 | 网格压力积分 → `force_magnitude`、压力变化率 → `object_deformation` |

  原代理值一律改挂 `raw_sensor_values`，并标注单位（多数是
  `dimensionless, uncalibrated`）。对应能力声明 `capabilities["force_magnitude"]`
  改为 `False`。

  `gelsight` 是特例：数据集本身带标定力向量 `traj["forces"]`，此前却拿形变冒充
  力——放着真力数据不用。现在有 `force_vector_N` 时 `force_magnitude` 取力向量
  模长（真实牛顿值）并报 L3，无标定时才为 `None`。

- **`contact` / `slip_event` 改为三态 `bool | None`**：此前是 `bool`，默认
  `False`。`None` 表示"该帧或该数据集无法给出这个判断"，与 `False`（"确定没有"）
  是两件事。

  此前 `False` 同时承担两种含义，产生三个互相矛盾的行为：`tashan_ts_f_a` 适配器
  已经在对无滑移判据的数据填 `slip_event=None`，但 `validate()` 判它非法、
  `to_dict()` 照常输出 `null`、`from_dict()` 的 `bool(None)` 又读回 `False`——
  写进去是"不知道"，读出来是"确定没滑"。

  受影响的出口全部改为显式区分：

  | 出口 | `None` 的表示 |
  |---|---|
  | JSON | `null` |
  | CSV | 空字段（读回还原为 `None`；`"0"` / `"false"` 才是 `False`） |
  | HDF5 | 原生可存 |
  | FTP1 矩阵 | `NaN`（纯浮点矩阵装不下 `null`） |
  | 统计 | 单独计 `contact_unknown_frames` / `slip_unknown_frames` |

  未知帧不并入"非接触"一侧：接触率的分母仍是全部帧，但未知量单列，下游能区分
  "接触很少"和"大量帧根本不知道有没有接触"。

- **五个视觉触觉适配器的 `object_deformation` 恒为 `None`**：`gelsight` /
  `vtouch` / `daimon_dataset` / `daimon_dm_tac` / `ycb_slide` 此前把**图像强度
  RMS**（无量纲）填进这个单位是 mm 的字段。相机看到的是传感器弹性体的亮度变化，
  不是物体被压下去多少毫米。

  规范依据 TL-6.4-1 / TL-6.4-2：未识别形变对象时不得报告 `object_deformation`，
  弹性体形变必须作为派生特征记在 `sensor_specific`。原值移到
  `sensor_specific.deformation_image_rms`，带 `unit: "1"`、`method_id`、
  `namespace: "image_intensity"`——数据不丢，但不再冒充长度。

  对应能力声明 `capabilities["object_deformation"]` 改为 `False`。

  同一处修正也进入迁移路径：`tlabel/v3/migrate.py` 不再把 V2 的
  `object_deformation` 当毫米直接搬运，改为记 `unknown_for_migration` 并把原值
  留在 `sensor_specific.legacy_object_deformation`。

  `gelsight` 的 `force_magnitude` **不受影响**：该数据集本身带标定力向量，
  取模长是真实牛顿值，属于合规的真力数据。

- **`paxini_gen3` 的 `force_magnitude` 改为输出牛顿值**：SDK 给的
  `total_force_n` 本来就是标定牛顿值，此前却 `min(total_force_n / 50.0, 1.0)`
  归一化到 [0,1]——5N 变成 0.1，超过 50N 还被截断成 1.0。而 `gelsight`（‖F‖）、
  `touchd`（√(fx²+fy²+fz²)）、`xela`（norm(total)）、`sharpadex` 都给牛顿值，
  同一字段跨适配器差 50 倍，聚合统计与跨传感器训练特征全部失真。

  该格此前在证据矩阵里唯一的断言是 `assert schema.force_magnitude is not None`，
  所以值错了 50 倍、测试依然全绿——存在性断言证明不了数值正确性，这是本次
  阶段 6 复核里最典型的一例。现已补上单位回归测试并加强 v17 e2e 的断言。

### Removed

- **公开仓库与发布包里的内部工作产物**：`paper/`、`docs/ROADMAP_industrial_datasets.md`、
  `docs/_env_snapshot.md`、`docs/adapter-principles.md`、`scripts/check_env.py`、
  `scripts/check_package_contents.py`。

  这些文件是本地/云端工作流的产物，对公开读者无价值，且包含内部绝对路径、
  本地主机名、工程成本测算与论文占位符。0.25.0–0.25.2 的 sdist 曾包含其中
  三份，本版起不再包含。`.gitignore` 已加规则防止再次入库。
- **`docs/TLabel_Design_Document.md`**：与 `docs/DESIGN.md` 是同一文档的两个版本
  （v2.2 vs v2.1）。已把 v2.2 内容合并进 `docs/DESIGN.md`，删除重复文件；其中
  「论文叙事指南」「社区沟通话术」两章属内部材料，未随文档保留。

### Added

- **`tlabel/v3/` —— Schema V3.0 参考实现**：`schema.py`（数据类与序列化）、
  `validator.py`（规则校验，输出带 `clause` 的 finding）、`migrate.py`
  （V2 → V3 迁移）。V3 与 V2 并存，互不破坏。

  迁移工具遵守两条铁律：**不能推断**（V2 没有的信息不能凭空出现）、
  **不能丢失**（旧值必须留在可追溯位置）。语义不明的字段一律记
  `unknown_for_migration` 并附审计条目，宁可拒绝也不产出"看起来成功、实际
  全 null"的数据集。
- **`TLabelSchemaV2.validate(capabilities=...)`**：可选的能力↔帧值交叉校验通道。
  声明为 `False` 的维度，对应字段必须是 `None`；填 `0.0` / `False` 会报错。
  这是打通"能力声明"与"实际帧值"的第一条校验，此前两者可以完全脱节。
- **`describe()` 的统计条目新增 `missing` 字段**：记录该字段缺失了多少帧。
  全缺失的字段不产出统计条目（保持原契约：只描述有数据的字段）。

### Fixed

- `grabette` 的滑移检测此前读 `schema.force_magnitude` 作 `prev_total`，该字段
  改为 `None` 后会静默失效；改从 `raw_sensor_values["pressure_integral"]` 取。
- 多个适配器的 22 维 v1 特征 dict 删掉 `force_magnitude` 键及 `force_mag =
  deformation_mag` 别名——这个别名只会诱导下游把它当力用。
- `daimon_dataset` 的 `nf_mag` fallback 从已删除的 `force_mag` 改为
  `deformation_magnitude`。
- `gelsight` 的 `deformation_magnitude_peak` 当前值等于 `deformation_magnitude`
  （RMS），并非真峰值；改值会影响既有 classifier 一致性，暂只标记待清理。
- `predict/engine.py` 的 `fit()` 配对错位：此前先过滤出非缺失值再 `zip(frames)`，
  中间只要有一帧缺失，后面的 `(值, 帧)` 配对全部错位，算出的
  `contact_mean` / `no_contact_mean` 是错的。改为先保留配对再过滤。
- `quality/scorer.py` 把未知接触当成"确定没接触"：`1.0 if contact else 0.0`
  把 `None` 压成 `0.0`，一致性规则于是对着一个假前提判违规，把"不知道"报成
  "数据自相矛盾"。改为未知帧整帧跳过，滑移未知时不参与 Rule 2/3。
- `core/annotation.py` 把未知接触误判成事件：`not None` 为 `True`，
  "未知 → `True`"被当成一次 `contact_onset`，"`True` → 未知"被当成一次
  `contact_loss`，凭空生成标注。改为两端都确定才判。
- CSV 往返把未知读成 `False`：导出未知写成空字段，读回是空串，
  `bool("")` 得到 `False`——同一个坑换了个入口。`_tristate()` 加字符串分支：
  空串还原 `None`，`"0"` / `"0.0"` / `"false"` 得 `False`（`bool("0") == True`
  是反向错误），无法解释的字面量抛 `ValueError`。
- `tashan_ts_f_a` 的无效标记分支把 uint16 无效值（65535）当成"确定无接触"：
  返回 `contact=False` + `force_magnitude=0.0`。违反 TL-5.1-3（*MUST NOT emit
  `false` to mean "not measured"*），且 0.0 会进入下游均值方差。改为
  `contact=None` / `force_magnitude=None`；`raw_sensor_values` 里的原始读数
  此前也被抹成 0.0，改为保留真实值。
- `paxini_px6d` 占位符适配器每帧返回 `contact=False` / `slip_event=False` /
  `confidence=0.0`：未实现被表达成"确定没有"。改为全部 `None`，
  `compliance_level` 仍由基类兜底为 `L1`。同类问题全仓库只剩这两处，已加
  `tests/unit/test_adapter_invalid_tristate.py` 锁住。
- `univtac` 的 `contact_centroid` 纵坐标恒为 `0.0`：三处「算不出就填零」叠加——
  `core/schema.py` 的 `from_tlabel_v1` 只拿到 `centroid_x` 时补 `[x, 0.0]`；
  `extract_schema` 的 dict 分支读不到 `sensor_specific` 里的 `centroid_y`；
  `_compute_centroid` 在掩码全空时返回原点。真实 57 帧数据此前 `y` 恒 `0.0`，
  修复后 `y ∈ [118.24, 120.75]`。`from_tlabel_v1` 那处影响所有走 v1 映射的适配器，
  现改为「两个分量齐才组点」。
- `tests/test_v18_real_hdf5.py` 自身跑不完：`main()` 里 `real_data = None` 是局部
  变量，嵌套函数用 `global` 赋值写到了模块级，下游标注测试全部拿到 `None`。
  改 `nonlocal` 后 18 项检查全通过。同时把「数据在场但检查失败 → `pytest.skip`」
  改成 `assert`——此前「有数据且跑挂」和「没数据」在 CI 里长得一样。
- **29 个测试函数是假绿**：断言包在 `try/except` 里，失败只记日志不抛，pytest
  永远绿。`test_v17_e2e.py`（10 个）、`test_v18_detect_image_shape.py`（8 个）、
  `test_v18_annotation_vis.py`（11 个）已加 `_assert_no_issues` 装饰器把失败
  传播给 pytest。`test_v17_e2e.py` 的 `main()` 还引用了不存在的
  `test_5_export_dual_mode`，退出码仍是 0——该文件自 v0.17 改名起就没真正跑过。
  修好后暴露的 3 处失败均是用例过时（常量合并、JSON 键移除、旧格式构造方式
  已删除），已按当前契约重写。

## [0.25.2] - 2026-12-01

重新打包发布，源码与 0.25.1 逐字节一致，无功能变化、无 API 变化。

0.25.1 的 wheel 与 sdist 中 `tlabel/viewer/templates.py` 被截断在 92 KiB
（94208 字节）处并以 NUL 填充至原长度，导入 `tlabel.viewer` 直接抛
`SyntaxError: source code string cannot contain null bytes`，整个 viewer 子包不可用。
仓库内文件完好，问题出在构建时从挂载卷读取大文件被截断。0.25.2 在独立工作树
重新构建，全包 63 个 `.py` 文件经 NUL 扫描为零。

请使用 0.25.2，不要安装 0.25.1。

## [0.25.1] - 2026-12-01

补丁版。仅修一个渲染崩溃，无 API 变更、无字段变更、无迁移动作。

### Fixed

- 批处理面板渲染崩溃：`viewer/batch_panel.py` 的质量分单元格写成
  `{quality:.1f if quality else '-'}`，format spec 里塞了 `if` 表达式，被解析成
  非法格式说明符。只要有 episode 数据进入渲染就抛 `ValueError`，
  `BatchProcessor.review()` 返回的批处理面板整体不可用。该错误自 0.23.1 起
  存在，0.23.1 / 0.24.x / 0.25.0 均受影响。改为
  `{(f"{quality:.1f}" if quality else "-")}`，并补
  `test_batch_panel_quality_cell_no_crash` 锁住有值与缺失两条分支。

## [0.25.0] - 2026-11-12

流式改造：适配器不再把整段触觉视频读进内存。**不是 breaking change**——`load()` 的签名与返回值逐字段不变，新增参数全部带默认值，原有 12 个适配器的现有调用代码一行都不用改。

这是处理工业级数据集的前置条件。单个 season 302,020 帧 × 4.03 MB/帧 = 1.2 TB，全量 3,240 万帧 = 130 TB，靠加内存解决不了。

同时新增 **Grabette 适配器**（`grabette`）：LeRobot v3.0 格式的双阵列纯压力触觉，6×6 + 4×8 不对称尺寸，48 个 episode / 19,353 帧，有接触帧 L2。

以及 **SharpaDex 适配器**（`sharpadex`）：双手机器人操作数据集，10 个指尖各 6 轴力/力矩（60 维，30 fps），74 个 episode / 27,361 帧，有接触帧 L3。数据集缺温度通道、`tactile_deform` 视频是空占位、`texture_class` 无法从可用信号推断，因此**不声明 L4**。

### Added

- **`SharpaDexAdapter`（`tlabel/adapters/sharpadex.py`）**：Sharpa Wave 六轴指尖力/力矩适配器，读 LeRobot v2.1 的 parquet + `observation.images.tactile_raw` 视频。60 维触觉按 `features["observation.tactile"]["names"]` 解析成 `(hand, finger) → {axis: idx}`。新增 extra `tlabel[sharpadex]`。
- **`GrabetteAdapter`（`tlabel/adapters/grabette.py`）**：Grabette 双阵列压力阵列适配器，读 LeRobot v3.0 的 `data/**/*.parquet`。触觉在 parquet 里，无视频解码，只依赖 `pyarrow`。新增 extra `tlabel[grabette]`。
- **`DataAdapterBase.iter_frames(file_path, **kwargs) -> Iterator[TLabelFrame]`**：流式入口。基类默认实现基于 `load()`（语义正确但不省内存），具体适配器可覆盖为真流式。
- **`TLabelData.streamed` / `TLabelData.aggregate_stats`**：标记"这批数据不是完整帧序列"，并提供 `num_frames` / `contact_ratio` / `slip_ratio` / `duration_s` / `phase_counts`。`streamed=True` 时 `num_frames` 与 `duration_s` 改读 `aggregate_stats`，避免下游把 `frames=[]` 误判成空数据。
- **`DaimonDatasetAdapter.iter_frames()`**：真流式实现，deformation / shear 两路视频以 ffmpeg / cv2 生成器配对消费，内存与单帧大小同阶。
- **`DaimonDatasetAdapter.load(stream=True)`**：只算聚合统计量，不保留帧列表。

### Changed

- `_extract_video_frames` / `_extract_ffv1_frames_streaming` 拆出真生成器 `_iter_video_frames` / `_iter_ffv1_frames`，旧函数保留为 `list()` 薄包装，既有调用方不受影响。后者的名字此前名不副实：叫 streaming，返回的却是 `List`，整段视频照样全部进内存。
- `_infer_phases` 抽出 `_PhaseTracker` 状态机类，改为逐帧在线推进，不再等整段处理完回填。`_infer_phases` 本身保留，改为驱动同一个 tracker，两者输出保证一致。
- `load()` 改为 `_iter_load()` 的薄包装。

### Performance

30,000 帧 episode（96×72 gbrp16le 触觉视频），`tracemalloc` 峰值：

| 路径 | 峰值内存 | 耗时 |
| --- | --- | --- |
| v0.24.2 `load()` | 2,625 MB | 142.5 s |
| v0.25.0 `load()` | 124 MB | 126.6 s |
| v0.25.0 `load(stream=True)` | 85.5 MB | 125.3 s |
| v0.25.0 `iter_frames()` | 44.9 MB | 117.9 s |

v0.24.2 的 2.6 GB 全部来自视频帧数组（30,000 × 96×72×3×4 B ≈ 2.5 GB），随分辨率线性增长——换成真实的 288×384 会到 40 GB，直接 OOM。改造后内存占用与视频分辨率、episode 长度都无关。

### Fixed

- **ffmpeg 子进程泄漏**：生成器被提前 `break` 或抛异常时，`_iter_ffv1_frames` 在 `finally` 里依次 close stdout → `terminate()` → 5 秒超时后 `kill()` 三级兜底。
- **`meta/tasks.parquet` 任务描述读成数字**：LeRobot v3.0 把任务文本写成 pandas index（parquet 的 pandas metadata 里 `index_columns: ["task"]`），`df.columns` 里只有 `task_index`。只查列名会退化成 `{task_index: task_index}`，任务描述变成 `0`。`_load_tasks` 改为依次查列名、再查 index 名。
- **`contact_region` 输出非法枚举值**：Grabette 适配器最初把九宫格位置（`middle_left` / `bottom_center` 等）直接写进 `contact_region`，而 `VALID_CONTACT_REGIONS` 只有 `palmar / digital / lateral / proximal / distal / dorsal / other`。`tlabel validate` 此前不调用 `TLabelSchemaV2.validate()`，所以这个违规一路溜过 CLI 校验。现改为 `contact_region` 恒取 `palmar`，九宫格位置降级到 `sensor_specific["grid_region"]`。
- **无接触帧错标 L2**：无接触帧 `force_magnitude` 为 `None`，但适配器仍标 `compliance_level = "L2"`，违反 Schema 校验规则「`level_num >= 2` 必须 `force_magnitude` 非 `None`」。全量 19,353 帧里有 11,701 帧受影响。现改为无接触帧降 L1，有接触帧保持 L2。

### Datasets

Grabette 实测（`CarolinePascal/grabette-tactile-full-synced`，Apache-2.0，全量 48 个 episode / 19,353 帧）：

| 项 | 值 |
| --- | --- |
| 数据集总大小 | 239.7 MB（其中视频 238.0 MB，适配器完全不读） |
| 适配器实际需要 | 1.7 MB（`meta/` + `data/`） |
| 处理耗时 | `iter_frames()` 42.6 s / `load()` 49.2 s（48 个 episode 全量） |
| 峰值内存 | `iter_frames()` 33.9 MB / `load()` 80.7 MB |
| `compliance_level` | L2 × 7,652（有接触）+ L1 × 11,701（无接触） |
| `manipulation_phase` | idle 11,492 / stable_contact 7,126 / slip 470 / re_contact 156 / release 55 / initial_contact 54 |
| `contact_region` | 恒为 `palmar`（单指尖指腹，全量 7,652 个接触帧） |
| `sensor_specific["grid_region"]` | 九宫格 9 种全部出现（middle_center 3,455 / middle_left 1,634 / bottom_center 871 / bottom_left 837 / top_center 411 / middle_right 352 / top_left 39 / bottom_right 28 / top_right 25） |

**逐帧 `compliance_level` 按接触状态取值**：L2 的定义要求 `force_magnitude` 非 `None`，无接触帧没有力可报，因此降为 L1（与 `touchd` / `demo` 的处理一致）。适配器 `capabilities` 仍声明 `default_compliance_level = "L2"`。全量 19,353 帧过 `TLabelSchemaV2.validate()` **0 失败**。

**`contact_region` 用 Schema 枚举，不用九宫格**：`VALID_CONTACT_REGIONS` 是 `palmar / digital / lateral / proximal / distal / dorsal / other`（手部解剖分区）。Grabette 是单指尖传感器，数据集未文档化阵列哪一侧朝指尖、哪一侧朝近端，把九宫格硬映射成 `distal` / `proximal` 属于编造。故 `contact_region` 恒取 `palmar`，阵列内部位置写进 `sensor_specific["grid_region"]`。

**单位说明**：数据集未文档化触觉读数物理单位，也未提供标定系数。`force_magnitude` 是网格压力积分（无量纲原始读数），`slip_velocity` 是归一化坐标/秒，`object_deformation` 是无量纲压力变化率。不填 0、不虚构牛顿值；`sensor_specific` 保留 `raw_grid_1` / `raw_grid_2` 原始读数供下游自行换算。`force_vector` / `torque_vector` 恒为 `None`——单轴法向压力拿不到切向分量。

**slip 阈值**来自该数据集 7,596 个"接触→接触"帧对的实测分布：质心位移 p95 = 0.053、压力相对变化 p95 = 0.22，取整为 `0.05` / `0.25`。换传感器应重新标定，两个阈值都可通过 kwargs 覆盖。

### Datasets（SharpaDex）

SharpaDex 实测（`Sharpa-Robotics/SharpaDex-v1.0`，CC-BY-4.0，`place_ball_in_box` 的 1 个 season，74 个 episode / 27,361 帧）：

| 项 | 值 |
| --- | --- |
| 数据集总大小 | 约 19.6 GB（一个 season）；适配器实际需要 `meta/` + `data/` 共 30.7 MB |
| 处理耗时 | `iter_frames()` 23.4 s（74 个 episode 全量）/ `load()` 8.4 s（单 episode，含 `tactile_raw` 视频解码） |
| 峰值内存 | 167.0 MB |
| `compliance_level` | L3 × 14,249（有接触）+ L1 × 13,112（无接触） |
| `contact` | 14,249 / 27,361，`slip_event` 773 |
| `contact_region` | 恒为 `digital`（10 个点全在指尖） |
| `manipulation_phase` | pre_contact 13,112 / lift 5,813 / hold 5,023 / grasp 1,895 / place 1,518 |
| `sensor_specific["phase_source"]` | annotation_segment 22,335 / contact_heuristic 5,026 |
| 受力最大手指 | right_thumb 8,744 / right_index 4,862 / right_middle 643（左手全程 ≤ 0.085 N） |
| `object_deformation` | 有接触帧有值，取该帧各受力手指 tile 的最大变化像素比例 |
| 单 episode 导出 | 459 帧 → 1251.9 KB，`validate` 0 错误 0 警告 |

**`force_magnitude` 是十指模长之和，不是单指力**。数据集 README 明确写着力/力矩表达在各自 `*_elastomer` 局部系，10 根手指的矢量不在同一坐标系，直接相加没有物理意义。因此 `force_magnitude = Σ‖f‖₂`（标量，与坐标系无关），`force_vector` / `torque_vector` 只取当帧受力最大那根手指的矢量，并在 `sensor_specific` 记录 `force_vector_finger` 和 `force_vector_frame = "fingertip_elastomer_local"`。

**`contact_centroid` 在手指序位空间**。触觉是 10 个离散点，没有连续表面，质心按各指力模长加权落在 `x ∈ {0.1, 0.3, 0.5, 0.7, 0.9}`（thumb→little）、`y ∈ {0.25, 0.75}`（left/right）。`sensor_specific["contact_centroid_space"] = "finger_ordinal"`，不是物理坐标。

**`manipulation_phase` 用数据集的 `segments`**。`meta/annotations.jsonl` 每行带 3 段动作标注（pick / move / place），映射到 Schema 枚举：pick 有接触 → `grasp`、无接触 → `pre_contact`；move → `lift`；place → `place`；段外（363-458 帧，松手收尾）有接触 → `hold`、无接触 → `pre_contact`。`subtask_index` 的取值 `3` 是占位符不是第四个子任务——`subtasks.jsonl` 第 4 行是全局任务描述。

**`object_deformation` 来自 `tactile_raw` 的逐像素差异**。视频是 10 个指尖相机拼图，**2 行 × 5 列，row 0 = left，row 1 = right，col 0..4 = thumb / index / middle / ring / little**，每 tile 320×240。取 `|frame − 基线|` 中超过 15 灰度的像素比例作为形变代理（基线 = 前 30 帧均值）。实测 episode 0 的 right_thumb：空手 0.0000、抓稳 0.56、释放后残余 0.03-0.08。**不用全局 std**：接触时 std 只从 32.69 升到 34.53（+5.6%），Laplacian 方差变化不到 10%，与 H.264 压缩噪声同量级，被传感器表面固定的棋盘格纹路稀释。

**为什么只到 L3**：三个数据本身的限制，不是适配器缺陷——

1. `observation.images.tactile_deform` 74 个文件共 9.9 MB（每个 0.08-0.19 MB），459 帧全部 `mean=0, std=0`、相邻帧差 0.000，是空占位文件。ROADMAP 原本计划从这里取 `object_deformation` 和 `texture_class`，实际一个都取不到。
2. `texture_class` 的 6 个枚举需要物体表面纹理信息，`tactile_raw` 拍的是指尖弹性体形变，看不出被接触材质。恒为 `None`，`capabilities["texture_class"] = False`。靠"任务描述说是球、球是光滑的"填值不是触觉标注。
3. 数据集不提供温度通道，`temperature` 恒为 `None`，`capabilities["temperature"] = False`。

13 维里实际有值 11 维（缺 `texture_class` / `temperature`），`TLabelSchemaV2.validate()` 全量 27,361 帧 0 失败。

**v3.0 不可下载**：同一 season 的 `lerobot_v3.0/` 下所有文件返回 503/502（三次验证规律稳定），只能用 `lerobot_v2.1`。适配器按 `info.json` 的 `data_path` / `video_path` 模板解析，模板含 `{file_index}` 时会去 `meta/episodes/` 查真实映射，查不到报错而非猜测。

### Compatibility

逐字段一致性实测（daimon 真实数据集，663 帧）：

- `load()` 输出与 v0.24.2 **完全一致**，唯一差异是新增的 `streamed` 字段（`None` → `False`）与 `aggregate_stats`。
- `iter_frames()` 产出的帧与 `load().frames` 逐帧一致（14 维 Schema V2、`sensor_specific`、`manipulation_phase`、`confidence` 全部对齐）。
- 末帧复用语义（原 `fidx = min(i, len-1)`）在流式下精确复现：deformation 耗尽后复用最后一帧，shear 独立判断是否耗尽，相机 fallback 的双帧滑动窗口也一致。

### Tests

- 627 passed, 4 skipped。其中 60 个是 `tests/test_adapter_grabette.py` 新增（双阵列统计、九宫格位置、`contact_region` 枚举合法性、逐帧 L1/L2 判定、单位不虚构、slip 阈值、流式与 `load()` 一致、pandas index 任务描述），57 个是 `tests/test_adapter_sharpadex.py` 新增（60 维名字解析、v2.1/v3.0 路径模板、十指模长求和、最大指矢量、手指序位质心、`segments` 到 phase 的映射、L1/L3 判定、`validate()` 全通过、`per_finger` 的 JSON 可序列化）。
- Windows 下需设 `PYTHONUTF8=1`：`test_json_export` 因 `open()` 未指定 encoding 在 GBK 环境下读 UTF-8 JSON 失败，是既有环境问题，与本次改动无关。

---

## [0.24.2] - 2026-10-30

修三个"第一眼就会撞上"的问题：装完包跑 `tlabel.demo()` 和 `tlabel validate`，都会立刻看到不一致。

### Fixed

- **`tlabel.demo()` 的 capabilities 声明与实际输出不符**：`demo_data/*.json` 携带的是 22 维时代的旧 caps（`has_image` / `has_force` / `dimensions`），与 Schema V2 的 13 个能力键无交集，归一化后为空集，此前退化为"只声明 `contact`"。但帧里明明有真实数据——gelsight demo 有 106 帧 `force_magnitude`、17 帧 `slip_event`、150 帧 `object_deformation`，文件头却只写 `contact`，违反 S-6.3-3。下游按 caps 判断字段是否存在会整列漏读。改为扫描帧内容反推声明（`_infer_capabilities_from_frames`）：`None` 视为缺失、bool 的 `False` 视为有效判断、数值与向量只在出现过非零值时声明。旧 caps 仍完整保留在 `episode_info["legacy_capabilities"]`。
- **`tlabel validate` 对本工具导出的文件报警告**：导出器 `to_dict()` 写 `format: "tlabel_schema_v2"`，而校验器只认旧 22 维的 `"tlabel_v2"`，于是导出完顺手校验会得到 `⚠️ format 为 'tlabel_schema_v2'，预期 'tlabel_v2'`。两者都是本工具产出的合法标记，校验器改为同时接受。

### Added

- **`tlabel --version`**：此前只有 `tlabel version` 子命令，`--version` 会报 `unrecognized arguments`。`--version` 是 CLI 通用约定，新用户第一反应都是敲这个。

### Tests

- 新增 13 个测试：内置 demo 的 caps 必须覆盖帧实际输出（参数化覆盖全部 11 个 demo）、caps 必须是 13 键合法子集、`legacy_capabilities` 仍保留、gelsight 力/滑移声明的回归锚点；validate 接受两种 format 标记且未知标记仍告警；`--version` 与 `version` 子命令均可用。508 passed, 1 skipped。

---

## [0.24.1] - 2026-10-29

补发版，修正 v0.24.0 的打包缺陷。

### Fixed

- **`lerobot` extra 缺失，LeRobot 读写装完包即报错**：`tlabel/converters/lerobot.py` 有三处 `Table.to_pandas()`，但 pyproject 从未声明过 LeRobot 相关的 extra，主依赖也只有 numpy + pyyaml。用户执行 `pip install tlabel` 后调用 LeRobot 导出/写回会直接 `ModuleNotFoundError: No module named 'pandas'`。新增 `lerobot = ["pyarrow>=10.0", "pandas>=1.5"]`，并同步进 `all` 与 `dev`。
- 无代码改动，无 API 变化。

### CI

- 固定 runners 到 `ubuntu-22.04`：`ubuntu-latest` 已升级到 Ubuntu 26.04，其 setup-python 不再提供 Python 3.9，导致 unit-tests (3.9) 长期失败（自 v0.23.3 起）。

---

## [0.24.0] - 2026-10-29

> 迁移说明见 [MIGRATION.md](MIGRATION.md) 的 v0.23 → v0.24 一节。

### ⚠️ Breaking Changes

- **`capabilities` 收敛为闭合的 13 键布尔集合**：合法键由 `tlabel/core/capabilities.py` 的 `CAPABILITY_KEYS` 唯一定义（与 `schema/tlabel-schema.json` 同源）。`contact` 必填（S-7.4-1），`compliance_level` 禁止出现（S-7.4-2）。旧 22 键能力字典（`has_image` / `has_force` / `dimensions` / `texture_energy` / `edge_density` / `shear_field_*` 等）不再被任何内置适配器产出。**读路径保持宽容**：旧文件仍可加载，非法键被剔除并原样保留到 `episode_info["legacy_capabilities"]`。
- **9 个适配器的 `load()` 改走 `extract_schema()`**：`daimon_dataset` / `daimon_dm_tac` / `paxini_dataset` / `paxini_gen3` / `tacquad` / `touchd` / `univtac` / `vtouch` / `ycb_slide` 此前绕过 `extract_schema()` 直接调用 `TLabelSchemaV2.from_tlabel_v1()`，导致 L3 增强全部丢失。**导出文件的帧内容因此变化**：`compliance_level` 不再恒为 `L1`、`slip_velocity` 不再恒为 `null`、`force_vector` 不再 Fy 恒 0。基于旧（错误）输出的下游基线需要重新生成。
- **`get_capabilities()` 统一为无参**：`TLabelAdapter` 此前要求 `file_path`，破坏了基类契约。文件驱动的能力查询改用新增的 `get_capabilities_for_file(path)`。
- **`ExporterResult.stats` 键统一为 `num_frames`**：此前 `json`/`csv`/`hdf5`/`lerobot` 用 `frames`、`ftp1` 用 `time_steps`。读 `stats["frames"]` 的代码需要改。
- **`-f lerobot` 语义显式化**：CLI 的 `lerobot` 一直指"新建数据集"（registry 里叫 `lerobot_create`），现已通过别名映射固定下来；写回已有数据集需显式指定 `-f lerobot_writeback`。旧命令行为不变。

### Added

- **CLI 信息命令增强**：`tlabel list --verbose` 输出每个适配器的类名、模块、默认合规等级、能力明细与非法键警告；`--json` 供脚本消费。`tlabel info <adapter>` 补齐同样信息并支持 `--image-shape`。
- **`tlabel export` 接入导出器注册表**：`-f` 现支持 8 种格式（`json` / `csv` / `hdf5` / `lerobot` / `lerobot_writeback` / `ftp1` / `rlds` / `ros2`），非法格式会列出可用项。其中 `rlds` 与 `ros2` 为预留导出器，当前为占位实现。新增 `--sensor` / `--areas`（FTP-1）、`--overwrite`（LeRobot 写回）。
- **批量导出**：`tlabel export <目录> -f <格式> --batch`，递归按适配器支持的扩展名处理，保持子目录结构，单文件失败不中断其余，退出码反映失败数。
- **`capabilities` 出口归一化与严格模式**：新增 `normalize_capabilities()` / `strict_enabled()`。所有出口（`TLabelData.to_dict()`、LeRobot 导出、HDF5 writer）统一过白名单，保证产物 schema 合法。设 `TLABEL_STRICT_CAPABILITIES=1` 后，不合规数据在出口直接抛 `ValueError` 而非静默修复。
- **适配器 conformance 守护测试** `tests/unit/conformance/test_capabilities_conformance.py`（78 个用例）：钉死 13 键合规、`contact` 必填、`compliance_level` 禁入、`get_capabilities()` 无参契约、导出产物与 JSON Schema 一致、Python 常量与 schema JSON 同源。

### Fixed

- **LeRobot 写回读不回自己产出的数据集**：`lerobot_create` 产出 LeRobot v2.1 的嵌套布局 `data/chunk-000/episode_000000.parquet`，但 `lerobot_to_tlabel()` / `tlabel_to_lerobot()` 用 `glob("*.parquet")` 只匹配平铺布局，导致 `No parquet files found`。改用 `rglob`，两种布局都能覆盖。
- **LeRobot 写回破坏 v2.1 目录结构**：写回时把全部 parquet 合并成单个 `data/chunk-0000.parquet` 再 `unlink` 原文件，会压平多 episode、使 `meta/episodes.jsonl` 的分片信息失真。改为记录每个文件的行区间后原地逐文件更新。
- **批量导出把 0 帧文件当成功**：适配器对无效输入返回 0 帧 `TLabelData` 而不报错，此前会打印成功并产出空文件。现在单文件与批量路径都校验 `num_frames > 0`。
- **`daimon_dataset` 的无视频降级逻辑作用于已删除的旧键**（`texture_energy` / `edge_density` / `shear_field_*`），是死代码。改为降级 `force_vector` / `slip_velocity` / `object_deformation`。
- **`paxini_gen3` / `tacquad` 的 `get_capabilities()` 签名违规**：前者带 `file_path` 参数、后者缺返回类型标注，均已修正。

### Documentation

- 新增 `MIGRATION.md` 的 v0.23 → v0.24 章节：13 键规则、旧 22 键的三类去向、旧文件读取行为、帧内容变化清单、CLI 变化、严格模式、适配器自查清单。
- `docs/tlabel-format.md` §capabilities 补规范性说明（闭合键集、13 键 vs 14 维的区别、声明与输出必须一致、旧文件兼容）。
- `docs/annotation-spec.md` 补 `capabilities` 契约。
- `docs/spec/tlabel-spec-v1.md` §11 的 D-13 / D-17 / D-18 标记为已解决。

### Tests

- 479 passed, 1 skipped（此前 383 passed，skip 数不变）。新增 78 个 conformance 测试、13 个 `capabilities` 归一化/严格模式测试、5 个 CLI 导出格式别名测试。
- 移除 `tests/unit/test_edge_cases.py` 中对 `TypeError` 跳过的豁免分支——适配器签名已统一，该豁免不再需要。

## [0.23.3] - 2026-10-26

### Fixed

- **LeRobot 写回路径静默丢失向量与枚举字段**（数据损坏，优先级最高）：`tlabel_to_lerobot()` 在把标注写回已有 LeRobot 数据集时，对所有非标量字段一律填 `0.0`。这导致向量字段（`contact_centroid` / `force_vector` / `torque_vector` / `slip_velocity`）和枚举字段（`contact_region` / `manipulation_phase` / `texture_class` / `compliance_level`）被静默抹平——不报错、不告警。0.23.1 的崩溃修复只是把异常改成了静默丢数据。现在两条 LeRobot 路径（`lerobot.py` 写回 / `lerobot_export.py` 新建）共用同一套编码实现，语义一致：向量取 L2 范数、枚举映射类别索引、缺失枚举用 `-1.0` 哨兵。
- **`capabilities` 中的 `compliance_level` 键**：`syntouch`、`tashan_ts_f_a`、`paxini_px6d` 三个适配器与 `demo.py` 的合成能力声明曾把 `compliance_level` 当作能力键输出。它是帧级元字段，不属于能力声明（规范 S-7.4-2 / C-15），已移除。这些文件此前无法通过仓库自带的 JSON Schema 校验（`additionalProperties: false`）。
- **LeRobot 导入的 `capabilities` 键未做白名单**：`lerobot_to_tlabel()` 曾把 parquet 的任意 feature 名直接当作能力键，可能产出 schema 非法文件。现在只保留 13 个合法能力键的交集。
- **内置 demo 数据的旧 `capabilities`**：`tlabel/demo_data/*.json` 携带 22 维时代的旧能力结构（`has_image` / `dimensions` / 旧字段名），与 Schema V2 的 13 键无可靠对应。加载时归一化为最小合法声明，原始结构完整保留在 `episode_info["legacy_capabilities"]`。

### Added

- **`tlabel/core/capabilities.py`**：13 个合法能力键的单一事实源，以及 `validate_capabilities()` / `filter_capabilities()` / `warn_if_invalid_capabilities()`。`TLabelData` 构造时会对不合规的 `capabilities` 发出 `UserWarning`（本版本只告警、不改写输出；出口归一化与 strict 模式留待 0.24.0）。
- **`tlabel/converters/_encoding.py`**：Schema V2 → 14 维向量的共享编码模块，`lerobot.py` 与 `lerobot_export.py` 共用。
- 新增 51 个测试：`tests/unit/test_lerobot_encoding.py`（编码正确性、两条路径一致性、端到端写回回归）与 `tests/unit/test_capabilities.py`（键集与 JSON Schema 一致性、校验/过滤、出口告警、脏源回归）。

### Notes

- 本次修复会改变 `tlabel_to_lerobot()` 的**输出数值**：此前被写成 `0.0` 的向量与枚举字段现在有真实编码。这属于 bug fix，但下游若有基于旧（错误）输出的基线，需要重新生成。
- 仍有 10 个适配器返回旧 22/23 键能力字典（`gelsight` / `paxini` / `daimon` / `daimon_dm_tac` / `tacquad` / `touchd` / `univtac` / `vtouch` / `ycb_slide` / `paxini_gen3`），会在 `TLabelData` 构造时产生告警。迁移计划见 `docs/internal/PIT7_capabilities_migration_plan.md`，安排在 0.24.0 完成。

## [0.23.2] - 2026-10-26

### Added
- **Normative format specification** (`docs/spec/tlabel-spec-v1.md`): a ROS REP-style normative specification for the TLabel data format — numbered normative clauses (`S-x.y-z`), RFC 2119 keywords, per-dimension field definitions (type, unit, requiredness, compliance-level threshold, example), compliance-level (L1-L4) decision rules, adapter conformance requirements, and a conformance-test checklist (C-01…C-16). `docs/tlabel-format.md` and `docs/annotation-spec.md` are now explicitly marked as *informative* and point at the specification.
- **Scenario templates** (`tlabel/scenarios/`): four YAML scenario definitions — `gelsight_grasp`, `paxini_force_control`, `tashan_fingertip`, `xela_uskin` — describing which schema fields, primitives and events matter for each data-collection scenario. New CLI commands: `tlabel template list` and `tlabel template validate [<id>|--all]`.

### Changed
- `pyyaml>=5.4` is now a core dependency (required by the scenario template loader).
- Packaging: `tlabel/scenarios/*.yaml` is now included in the wheel and sdist via `package-data` and a new `MANIFEST.in`.

### Documentation
- 20 documentation/code inconsistencies found while writing the specification are catalogued in `docs/spec/tlabel-spec-v1.md` §11. Notable ones: several `docs/` pages still describe the deprecated pre-v2.0 flat feature space, and `tlabel-format.md` documents top-level keys (`sensor_info`/`episodes`) and enum value sets that do not match the implementation.

## [0.23.1] - 2026-09-07

### Fixed
- Fix LeRobot converter crash when processing non-numeric fields (e.g., texture_class)

### Added
- Add LeRobot integration examples (examples/lerobot_integration.py)
- Add LeRobot Integration section to README (English and Chinese) 

## [0.23.0] - 2026-09-04

### Added
- **XELA uSkin sensor adapter** (`xela`): DataAdapter for XELA Robotics uSkin uSPa 46 tactile sensors (4×6 = 24 taxels × 3-axis Hall-effect sensing) and the UniTac-NV public dataset in CSV format (IROS 2025). Follows the DataAdapterBase standard pattern with dual parsing (header aliases + positional columns) and per-frame layout validation. Honest physical-unit policy: force fields default to `null` when the upstream dataset does not document force units, and the record upgrades to compliance level L3 once `force_scale` is provided. Contributed by gaolebaigao (PR #24).
- **UniVTAC adapter**: support for the new recording format's tactile keys `left_tactile` / `right_tactile` (legacy `*_gsmini` keys remain fully supported).

### Fixed
- **UniVTAC adapter `episode_info.sensor_ids` was always empty**: membership checks like `f'tactile/{key}' in f` were evaluated against the h5py root group (whose direct members are only top-level groups) *after* the HDF5 file had been closed, so every sensor key resolved as absent. The adapter now probes the `tactile` subgroup while the file is open and records the actually present sensor ids.
- **UniVTAC adapter `marker_count` was hardcoded** (1200 for legacy gsmini, 63 fallback for new keys): the sensor layout `marker_count` is now inferred dynamically from the marker dataset shape `(T, 2, marker_size, 2)` (using `shape[2]`), falling back to the `SENSOR_CONFIG` value only when the dataset is unavailable or has an unexpected shape.
- **Tests: hardcoded local absolute paths** in `tests/test_v18_real_hdf5.py`, `tests/integration/test_v17_e2e.py` and `tests/unit/test_tacquad.py` polluted `sys.path` (causing the suite to import a stale developer copy of `tlabel`) and crashed pytest collection. Paths are now derived from `__file__`, and the real-HDF5 integration test skips gracefully when the source data files are not present.

## [0.22.4] - 2026-09-03
### Added
- LeRobot dataset exporter: create new LeRobot v2.1 datasets from TLabel annotations
- UI: LeRobot export panel in the Export tab
- Registry: new `lerobot_create` exporter plugin

## [0.22.3] - 2026-09-03
### Added
- **Schema v2.2 `raw_sensor_values`**: new optional field for raw sensor data retention, split out from `data_quality`
### Changed
- Tashan TS-F-A adapter now retains raw data in `raw_sensor_values` instead of `data_quality`
- `get_capabilities()` standardized to the 14-dimensional Schema V2 format
- Design document updated to v2.2 (three-layer sensor info architecture)

## [0.22.2] - 2026-09-03
### Changed
- Removed redundant sensor information from `provenance`; sensor info now follows the three-layer architecture without duplication

## [0.22.1] - 2026-09-03
### Fixed
- Removed invalid fields (`slip_direction`, `sensor_id`, `sensor_specific`) from the `TLabelSchemaV2` constructor call in `TashanTsFAAdapter`

## [0.22.0] - 2026-09-03

### Added
- **Tashan TS-F-A adapter** (`tashan_ts_f_a`): DataAdapter for RoboMIND V2.0 AgileX tactile data
  - Sensor: Tashan (他山科技) TS-F-A 3D Force fingertip sensor
  - Parses HDF5 files with shape `(T, 2, 6)` float32 tactile observations
  - 6D per-sensor: normal_force, tangential_force, tangential_direction, tangential_fx, tangential_fy, contact_indicator
  - 65535.0 (uint16 overflow) treated as invalid/no-contact marker
  - Compliance Level: L3 (full 3D force vector: fx, fy, fz)
  - Naming follows brand+model convention: `tashan_ts_f_a`
  - Validated against 2 trajectories: `data/` (1294 frames) and `data1/` (2066 frames)

## [0.21.1] - 2026-08-31

### Fixed
- **GelSightAdapter.load() P0 bug**: `load()` was using `TLabelSchemaV2.from_tlabel_v1()` instead of `self.extract_schema()`, causing:
  - `compliance_level` always set to L1 (default from `from_tlabel_v1`), ignoring real calibrated force data
  - Real force vectors (e.g., ATI nano17) only stored in `sensor_specific.force_vector_N` but not in standard `schema_v2.force_vector`
  - Fix: `load()` now calls `self.extract_schema(raw_frame_data)` with `force_vector_N`, enabling automatic L3 upgrade when calibrated force data is present
- **GelSightAdapter timestamp**: `timestamp_s` was hardcoded to `gidx / 30.0` instead of using actual `sample_rate` (GelSight=25Hz, DIGIT=60Hz)

### Validation
- Tested with Sparsh T1 Force dataset (Meta FAIR): 50 frames all correctly achieve L3 compliance level
- `schema_v2.force_vector` now contains real ATI nano17 force data (unit: Newton), matching `sensor_specific.force_vector_N`
- Backward compatible: when no `force_vector_N` is available, defaults to L2 as before

## [0.21.0] - 2026-08-28

### Added
- **Optional metadata fields** (non-invasive, fully backward compatible):
  - `data_quality`: User self-declared data processing level (Q1-Q4). Q1=raw, Q2=denoised/calibrated, Q3=third-party verified, Q4=full manual annotation + cross-sensor validation. TLabel provides the field and definition only — it does not perform data cleaning or quality judgment.
  - `provenance`: Minimal provenance metadata ("birth certificate") with 4 optional fields: `sensor_model`, `sensor_firmware`, `calibration_date` (ISO 8601), `sampling_rate_hz`. Only fields that directly affect data comparability and calibration are included; other lifecycle metadata belongs to data management platforms.
- Both fields serialize to JSON only when non-None, preserving backward compatibility with older annotation files.

### Validation
- New structure validators in `TLabelSchemaV2.validate()`:
  - `data_quality`: dict with enum `level` ∈ {Q1,Q2,Q3,Q4}, typed bool/str sub-fields
  - `provenance`: dict with typed string fields + positive numeric `sampling_rate_hz` + ISO date format for `calibration_date`
- Validation errors are independent from compliance level (L1-L4) rules.

### Tests
- 22 new tests in `tests/test_v21_metadata_fields.py`: backward compat, data_quality structure, provenance structure, round-trip serialization, validation independence.
- All 80 core tests (conformance + test_tlabel) still pass with no regression.

## [0.19.0] - 2026-08-06

### Added
- **Converter base layer** (`converters/base.py`): Unified converter interface (`BaseConverter` with `export()` method) plus a `get_converter()` registry, wrapping `LeRobotConverter` and `FTP1Converter` behind a consistent API

### Fixed
- **lerobot.py `_safe_float()`**: Fixed crash when converting vector/list fields (e.g., `contact_centroid`) — now safely handles vectors (takes magnitude), booleans (0/1), and None (0.0)

### Notes
- **This entry was corrected on 2026-10-26.** An earlier revision listed CLI commands (`tlabel convert`, `tlabel batch-convert`, `tlabel list-adapters`, `tlabel adapter-info`) and a 28-test suite for them. Those were developed on the `feat/v0.19.0-convert-cli` branch but were never merged into `main`, and therefore were never part of any published release. Only the two items above actually shipped in 0.19.0.
- **Known gap:** `converters/base.py` and the `_safe_float()` fix were not carried forward when development resumed on `main` for 0.20.0, and are absent from 0.23.1. Tracked for restoration.

## [0.18.2] - 2026-08-03

### Fixed

- `force_vector_field()` and `contact_region_overlay()` now handle single-channel (grayscale) input images — auto-convert to 3-channel RGB

## [0.18.1] - 2026-08-03

### Fixed
- **REGRESSION**: Moved `import math` to module level in `tlabel/core/taxonomy.py` — fixes `NameError` when `evaluate_rule()` computes `force_vector_magnitude` (the fix from v0.17.2 was lost during v0.18 refactoring)

## [0.18.0] - 2026-08-03

### Added
- **Image shape detection** (`detect_image_shape()`): Each adapter now reports its native tactile image dimensions `(H, W, C)`. Supports GelSight (240×320×3), PaXini (8×8×1), ToucHD, VTouch, and LeRobot converter integration with `image_shape`/`adapter` parameters
- **Annotation module** (`core/annotation.py`): Schema-aware annotation toolkit — `validate_annotations()`, `annotate_from_taxonomy()` (primitive auto-labeling from taxonomy rules), `annotate_events_from_data()` (event detection from signal patterns: contact_onset/loss, slip, force_spike, stable_grip), `clear_annotations()`, `get_annotation_summary()` with timeline view. `TLabelData` convenience methods: `.annotate_from_taxonomy()`, `.annotate_events_auto()`, `.validate_annotations()`, `.clear_annotations()`, `.get_annotation_summary()`
- **Tactile visualization** (`viewer/tactile_vis.py`): Rich visualization suite — `contact_heatmap()` (pseudo-color deformation overlay), `force_vector_field()` (quiver plot), `contact_region_overlay()` (centroid + region highlight), `composite_view()` (all-in-one from TLabelFrame), `frame_animation()` (GIF/HTML), `text_summary()` (text fallback). Three-tier degradation: Level 1 (numpy+image) → Level 2 (numpy only) → Level 3 (pure text)

### Fixed
- `contact_heatmap()` now accepts scalar intensity values (auto-broadcasts to full image)
- `force_vector_field()` now accepts list/tuple input (auto-converts to numpy array)
- `text_summary()` handles 2D force vectors (force_vector with only x,y components)

### Tests
- 52 unit tests passing (22 detect_image_shape + 30 annotation/visualization)
- 18 integration tests on real UniVTAC HDF5 data (schema_v2, 57+55 frames, GelSight Mini sensors)

## [0.17.2] - 2026-07-25

### Fixed
- **DEV-004**: Added missing `import math` in `tlabel/core/taxonomy.py` — `_resolve_field_value()` used `math.sqrt()` but math was only imported inside `evaluate_rule()`, causing `NameError`
- **DEV-005**: Lazy-load predict/quality/batch/augment modules via `__getattr__` — prevents eager sklearn/joblib import, reducing `import tlabel` time from ~1.06s to ~0.1s in full-extras environments
- **DEV-001**: `TLabelFrame.contact` and `TLabelFrame.slip_event` now return `bool` (matching TLabelSchemaV2 design) instead of `float`
- **DEV-002**: Added `_check_ml_deps()` helper in `tlabel/predict/__init__.py` with helpful `pip install tlabel[ml]` hint when ML dependencies are missing

## [0.17.1] - 2026-07-24

### Changed
- Documentation overhaul: aligned all docs to 14-dimensional Schema V2
- Updated README, annotation-spec, tlabel-format to reflect Compliance Level (L1-L4)

### Removed
- `examples/tacquad_benchmark/` directory (moved to [tlabel-bench](https://github.com/liesliy/tlabel-bench))

## [0.17.0] - 2026-07-24

### ⚠️ Breaking Changes
- **Schema V2 Only**: Removed all legacy `tlabel_v2` format support
- Schema expanded from 12 to **14 dimensions**: added `force_magnitude` (Required at L2+) and `compliance_level` (Required, L1-L4)
- `force_vector` downgraded from Required to **Optional (L3+)**
- Introduced **Compliance Level** system (L1 Basic → L4 Rich-Semantic)
- Introduced **dual base class architecture**: `DataAdapterBase` + `SensorAdapterBase`

### Added
- 7 public dataset adapters + 2 real-time sensor adapters
- CLI tools: `tlabel validate`, `tlabel info`, `tlabel export`
- JSON, CSV, HDF5 export support
- `compliance_level` auto-declaration per adapter

### Migration
- See [MIGRATION.md](MIGRATION.md) for v0.16 → v0.17 migration guide
- All code must use Schema V2 path; legacy format detection removed

## [0.16.0] - 2026-07-23

### Added
- Open architecture with dual base classes (`DataAdapterBase` + `SensorAdapterBase`)
- 7 dataset adapters (Daimon, PaXini, YCB-Slide, DM-TAC, etc.)
- CLI interface
- CSDN tutorial published

## [0.15.0] and earlier

Earlier versions used a feature-vector-centric design (18/22-dimensional). These have been superseded by the Schema V2 architecture introduced in v0.17.0.


# TLabel V3.0: A Semantic Standard for Tactile Manipulation Data

**Technical Whitepaper** · December 2026

Sheng Wu, Xi Luo — Niuxiu Technology, Hangzhou
DOI: [10.5281/zenodo.22227846](https://doi.org/10.5281/zenodo.22227846)

---

## Abstract

Tactile sensing is becoming the bottleneck of embodied AI. Cameras converged on COCO, text converged on CoNLL and Universal Dependencies, but touch has no shared vocabulary: every sensor ships its own binary layout, its own units, and its own notion of what a "force reading" is. The result is that tactile datasets cannot be merged, policies cannot be transferred across sensors, and benchmark numbers cannot be compared.

TLabel is an open standard and reference toolkit that defines what a tactile annotation means, independently of which sensor produced it. Version 3.0 rests on four principles: unify semantics rather than signals; represent missingness as three distinct states instead of zero-filling; express physical quantities in declared units or not at all; and compute conformance from the data rather than accept it from the producer.

This document explains why the two previous designs failed, what changed, and what the current standard and its ecosystem actually cover.

---

## 1. Why Tactile Data Has No Common Language

A GelSight sensor stores an episode as a `.pkl` of gel images with a mesh grid. A PaXini sensor stores a taxel array in `.h5`. Daimon ships `.parquet` in a LeRobot layout. XELA writes `.csv`, one column per taxel. UniVTAC uses HDF5 with two incompatible key layouts depending on the year the dataset was recorded.

None of these are wrong. Each is a reasonable local choice. The problem is that they share nothing above the byte level.

Three consequences follow, and all three are expensive:

**Datasets cannot be merged.** A team that wants to train on three public tactile datasets spends weeks writing three loaders and then discovers that the "force" column in dataset A is in millinewtons, in dataset B is a normalised pixel intensity, and in dataset C is the magnitude of the resultant force rather than its normal component. There is no way to tell which is which by looking at the data.

**Policies cannot be transferred.** A model trained on one sensor's representation cannot be evaluated on another's without rewriting the data pipeline. Cross-sensor generalisation — the thing that would make tactile foundation models worthwhile — is blocked at the format layer, not the model layer.

**Benchmarks are not comparable.** When one paper reports 95% grasp success on GelSight and another reports 92% on PaXini, the numbers describe different measurements. The field has no way to know whether the gap is algorithmic or definitional.

Vision solved this with a format that specifies what an annotation means, not how to compute it. Tactile has not.

---

## 2. Three Attempts, Three Failures

TLabel did not arrive at its current design directly. Two earlier versions were shipped, used, and then found to be wrong in ways that only became visible after real datasets went through them. Those failures are the most useful thing we can report.

### 2.1 A Feature Space That Belonged to One Sensor

V1 defined a 14-dimensional feature vector. V2 expanded it to 22. The expansion looked like progress: more dimensions, more coverage, more metadata. It was the opposite.

The first problem was unit ambiguity. The dimension `normal_field_magnitude` was a pixel-intensity differential on a GelSight sensor and a millinewton reading on a resistive array. Both were stored in the same slot. A downstream consumer reading `0.3` had no way to know whether that meant 0.3 mN or 0.3 units of image contrast.

V2's answer was to attach two metadata fields to every dimension — `raw_unit` and `physical_semantics` — so that the value was at least self-describing. That fixed the reporting problem but not the design problem.

The deeper issue is that **a feature space is one sensor's point of view**. Half of the 22 dimensions — `optical_flow_magnitude`, `optical_flow_direction`, `texture_energy`, `edge_density` — can only be computed from a vision-based tactile sensor. For a resistive taxel array, those dimensions are permanently null. A "complete" 22-dimensional schema that most sensors can fill eight slots of is not complete; it is a schema shaped around one modality and padded for the rest.

### 2.2 When Code Governs, Defects Become Standards

The V1 specification ended its chapter on conformance with this sentence:

> Where any statement in `docs/` conflicts with `tlabel/core/schema.py`, `tlabel/core/types.py`, or `tlabel/adapters/base.py`, **the code governs**.

This is a structural error, and its consequences were not theoretical:

**The specification could not constrain the implementation.** Any shortcut, once written into code, automatically became part of the standard. There was no mechanism by which a defect could be identified as a defect.

**Third parties could not implement independently.** A developer who followed the written specification would produce output that disagreed with the reference implementation. A developer who wanted agreement had to read Python source. The standard had degenerated into documentation for one package.

**Defects were institutionalised.** `force_magnitude` was populated with the RMS of gel deformation rather than the magnitude of the resultant force vector. `contact_centroid`'s y-coordinate was hard-coded in one adapter. Neither was caught, because the code defined correctness and the code did what it did.

V3 reverses the rule:

> The specification is authoritative. Code is one implementation of it, and implementations can be wrong.

### 2.3 Conformance That Producers Award Themselves

V2 carried a field called `compliance_level`, which a producer filled in with a value from L1 to L4. Nothing verified it.

The concrete case: the `daimon_dm_tac` adapter declared `force_magnitude: true` and reported compliance level L2, while the value it emitted was a deformation proxy multiplied by 100. Capability and value were never cross-checked, so no one noticed — not the adapter author, not the consumers, not any test.

A second inconsistency appeared in `tashan_ts_f_a`, which emitted a different compliance level per frame while `default_compliance_level` remained a class attribute. Two sources of truth, and no way for a downstream user to know which to believe.

A conformance level that the producer declares is a claim, not a fact. V3 removed the field entirely.

---

## 3. Four Principles

### 3.1 Unify Semantics, Not Signals

TLabel does not ask sensors to produce the same raw signal. It asks them to agree on what a given semantic field means.

This sounds like a smaller claim than it is. It means a vision-based sensor and a resistive array can both emit a `normal_force` field, and a consumer can treat them identically, even though one derives that number from gel displacement and the other reads it from a calibrated load cell. What must match is the definition, the unit, and the conditions under which the value is valid — not the physics that produced it.

The test we apply to every proposed requirement is a single question: **does this make it easier for a third party, with no involvement in the development, to implement the standard independently?** If the answer is no, the requirement does not belong in the specification.

### 3.2 Missing Is Not Zero

A fixed-width numeric array cannot distinguish a genuine zero reading from a channel that never produced a value. Every consumer downstream then trains on silence it believes is signal.

V3 makes the distinction explicit, with three states:

- `0.0` — a measured zero. The sensor was working and read zero force.
- `null` — not measured. No value exists.
- `false` — confirmed absent. For contact, the sensor determined there was no contact.

These are not interchangeable, and a producer is forbidden from using `0`, `false`, an empty array, or an empty string to mean "not measured".

Beyond the value itself, V3 defines six availability states. Four describe physical availability:

| State | Meaning | Recoverable |
|---|---|---|
| `not_acquired` | The capability exists, but this frame did not capture it | Yes |
| `invalid` | Captured but unusable — saturation, out of range, checksum failure | Maybe |
| `unsupported` | This producer does not have the capability at all | No |
| `unknown_for_migration` | Legacy data where the original state cannot be determined. Migration tools only | No |

Two describe workflow and applicability:

| State | Meaning |
|---|---|
| `not_annotated` | Data captured, annotation not yet done |
| `not_applicable` | The field is meaningless for this frame — e.g. `contact_centroid` when there is no contact |

Keeping physical and workflow states in separate categories matters because they answer different questions. `not_annotated` says how far annotation has progressed; `not_acquired` says why the physical quantity is missing. Collapsed into one list, a downstream consumer cannot tell "the data is incomplete" from "the data is complete but unlabelled" — and those require opposite responses. One means re-collect; the other means keep annotating.

They are categorised separately but not disconnected: a Core-level validator must recognise both workflow states on core fields and must not treat a frame carrying them as a conformance failure.

### 3.3 Millimetres or Null

`contact_centroid` must be in millimetres. If the sensor cannot produce a metric position, the field is `null` with an availability state of `unsupported`.

This is a deliberately strict rule, and it exists because the alternative was already tried. Under V1, the field accepted "pixels or millimetres". Under the V3 draft it had to be millimetres. In the shipped code it was populated with 0–1 normalised coordinates. Three answers to one question, and no way for a consumer to know which one they were reading.

Many tactile "force" measurements are, physically, pixel-space deformations that correlate with force. That is a legitimate thing to measure. It is not a legitimate thing to label as force. V3 requires the producer to either calibrate to a physical unit or declare the field unavailable — and to record, per channel, whether a value is a direct measurement, a derived transform, or absent.

### 3.4 Conformance Is Computed, Not Declared

V3 defines three levels, and they are not three grades of the same thing:

| Level | What is checked | May claim "TLabel V3.0 Conformant" |
|---|---|---|
| **Structural** | Keys exist, types match, unit codes are valid | **No** |
| **Core** | Structural + capability/value/status consistency + provenance on every non-null value + resolvable coordinate frames | Yes |
| **Extended** | Core + every `sensor_specific` entry fully structured + `method_id` traceable | Yes |

The specification contains several global requirements: every non-null field must carry provenance, capability and value must agree, every vector must reference a declared coordinate frame. A validator that only checks keys and types performs none of these checks. Reporting such a result as "conformance" — even as "minimal conformance" — would let a user believe the data meets the standard when nothing semantic has been verified.

**Structural is a scope of validation, not a level of conformance.** The naming has to carry that distinction, or it will be misread.

The achieved level is computed from the record's own `capabilities` and `field_status`. It is not a stored field. Storing it would create two sources of truth, and the V2 case above shows what happens when they disagree.

---

## 4. The Schema

### 4.1 Eight Core Fields

A field qualifies as core only if a third party can implement it from the specification alone, with no reference to a particular sensor.

| Field | Definition | Unit | Notes |
|---|---|---|---|
| `contact` | Whether the sensing surface is in detectable contact with an object | — | Boolean; may be human-annotated |
| `contact_centroid` | Position of the contact patch centroid in the sensor frame | mm | `null` + `unsupported` if the sensor cannot give metric position |
| `normal_force` | Force component along the surface normal | N | Must declare the contact-interface frame and normal vector |
| `force_vector` | Force vector at the contact | N | Three-component; requires a declared 3-D frame |
| `torque_vector` | Torque vector about a declared reference point | N·m | Requires `reference_point` resolvable in the same frame |
| `slip_event` | Whether slip occurred in this frame | — | Requires contact |
| `slip_velocity` | Velocity of the contact patch relative to the object | mm/s | 2-D frame lying in the contact tangent plane |
| `temperature` | Sensor surface temperature | °C | Optional for most sensors, but core when present |

### 4.2 Four Optional Extensions

`manipulation_phase`, `contact_region`, `texture_class`, `object_deformation`.

These were reviewed and deliberately **not** promoted to core. Each is either task-specific, taxonomy-dependent, or not yet stable enough that a third party could implement it identically. Promoting them would have raised the field count and lowered the standard's reliability.

### 4.3 Three Deprecated Fields

| Field | Why it was removed |
|---|---|
| `force_magnitude` | It was the resultant magnitude, not the normal component `F·n`. Two different physical quantities shared one name |
| `confidence` | No V3 equivalent; confidence in what, measured how, was never defined |
| `compliance_level` | Now a computed result, not a declared field |

Deprecated fields still parse, so older data loads. They are no longer part of the contract.

---

## 5. Capability, Value, Status

Every field carries three things that must agree: whether the producer has the capability, what value it produced, and what state that value is in.

| Capability | Value | Status required | Verdict |
|---|---|---|---|
| `false` | `null` | May be omitted — inferred as `unsupported` | Valid |
| `false` | non-`null` | — | **Violation** |
| `true` | valid value | Not needed | Valid |
| `true` | `null` | **Required** | Valid if `not_acquired`, `invalid`, or `not_annotated` |
| `true` | `null` | `unsupported` | **Violation** — the producer claimed the capability |

The last row is the one V2 missed. A producer that declares `force_magnitude: true` and then emits `null` with state `unsupported` is contradicting itself: it said it had the capability, then said it did not.

This matrix is what the `daimon_dm_tac` case would have failed. Under V2 there was no check; under V3 the declaration and the value are cross-examined, and a mismatch is an error, not a warning.

---

## 6. Coordinate Frames

Numbers and units can both be correct while the physical meaning is wrong. A `force_vector` of `[0, 0, 9.8]` is a valid three-vector in newtons. Whether it points up in the world frame or along the sensor's surface normal changes what it means entirely, and no JSON Schema can catch the difference.

V3 therefore requires every vector-valued field to reference a frame declared in the dataset's `frames_of_reference`, and the validator performs twelve coordinate-level checks, including:

- The referenced frame exists and its `frame_type` is one of four allowed values
- Handedness is right-handed
- Declared axes match the frame's dimension (2-D → x/y, 3-D → x/y/z)
- `contact_centroid` and `slip_velocity` reference 2-D frames
- `force_vector` and `torque_vector` reference 3-D frames
- `slip_velocity`'s axes lie in the contact tangent plane
- `torque_vector`'s `reference_point` is resolvable and in the same frame
- When `normal_force` declares `contact_interface_local`, a normal vector `n` must be supplied, with |n| within 1 ± 1e-3

Validating numeric type and unit alone is insufficient, and a conformant validator must implement these checks.

---

## 7. The Ecosystem

### 7.1 Fifteen Adapters

Fifteen adapters ship with the toolkit: thirteen for offline dataset formats and two for real-time hardware.

**Dataset adapters (13):** GelSight/DIGIT, Daimon DM-TacClaw, PaXini PXCap, UniVTAC (both the legacy `*_gsmini` and the newer `*_tactile` HDF5 layouts), TacQuad/AnyTouch, VTouch, ToucHD-Force/AnyTouch 2, YCB-Slide, SynTouch BioTac, Tashan TS-F-A, XELA uSkin/UniTac-NV, Grabette, SharpaDex.

**Real-time adapters (2):** PaXini GEN3, Daimon DM-Tac.

Adding a new sensor takes roughly half an hour: subclass `DataAdapterBase` or `SensorAdapterBase`, implement extraction, register. The base class supplies the validation and serialisation defaults.

### 7.2 Three Export Targets

| Target | Purpose |
|---|---|
| JSON (native V3) | The canonical form; human-readable, diffable, validator-checkable |
| LeRobot v2.1 / v3.0 | Direct integration with the HuggingFace robot-learning stack |
| FTP-1 / MTTS | Zarr layout for the FTP-1 tactile foundation model |

These are the three implemented targets. RLDS and ROS 2 bag are planned but not yet implemented, and the toolkit reports them as unavailable rather than silently producing something else.

### 7.3 Per-Channel Provenance

The v0.27.0 release adds channel-level provenance to the LeRobot export. For each exported tactile channel, `info["channels"]` declares whether the column is a direct measurement, a derived transform, or unavailable.

This matters because LeRobot's native schema has no way to express "this column is a proxy". Without the declaration, a normaliser computes statistics over a column that was never measured and a policy trains on values that look like data.

The design was developed in discussion with the LeRobot maintainers and is documented in issue #4469.

---

## 8. Relationship to National Standards

China's embodied-AI data standards took effect in late 2026:

- **YD/T 6771—2026**, *Quality requirements and evaluation methods for embodied intelligence datasets*, effective 2026-11-01
- **GB/Z 218.1—2026**, quality guidance for real-world embodied data
- **GB/Z 220—2026**, guidance for generated-data platforms

These standards specify what a dataset must satisfy. They do not specify how a tactile annotation is encoded, which is the layer TLabel occupies. The relationship is implementation, not competition: TLabel is one way to produce data that can be evaluated against those requirements.

A mapping between the YD/T 6771 quality dimensions and TLabel's conformance checks is in preparation.

---

## 9. Getting Started

```bash
pip install tlabel
```

```python
import tlabel

data = tlabel.load("episode.pkl")   # auto-detects the sensor format
print(data.describe())              # capability declarations and achieved level

data.export("episode.json")         # native V3
```

```bash
tlabel list                    # registered adapters
tlabel info gelsight           # what this adapter can and cannot annotate
tlabel validate episode.json   # which conformance level the file actually reaches
```

The validator reports the achieved level and cites the clause behind every error. It does not report a level the data has not earned.

---

## 10. What's Next

Three items are in progress:

**A public conformance test suite.** A seed corpus is published: [`tests/conformance/cases.yaml`](../tests/conformance/cases.yaml) holds 26 language-agnostic vectors across six categories — boundary, cross-implementation, migration, negative, positive, round-trip. `run_cases.py` runs them against any implementation with `--repo /path`; it does not import this codebase and does not require installing it. The cross-implementation category is the one that answers whether a third party can implement the spec independently. The corpus grows as gaps surface; it is not yet exhaustive.

**Alignment with LeRobot's tactile reader.** The channel-provenance contract is agreed in discussion; it lands when the upstream reader does.

**A calibration database.** Community-contributed sensor profiles that let `arbitrary_unit` features become physical measurements. Until then, uncalibrated channels declare themselves uncalibrated, which is the honest outcome.

---

## Appendix: Field Quick Reference

| Field | Core | Type | Unit | Required when |
|---|---|---|---|---|
| `contact` | Yes | bool | — | Always |
| `contact_centroid` | Yes | [2] float | mm | `contact` is true and the sensor is metric |
| `normal_force` | Yes | float | N | `contact` is true and force is measurable |
| `force_vector` | Yes | [3] float | N | Contact with a declared 3-D frame |
| `torque_vector` | Yes | [3] float | N·m | Torque sensing with a reference point |
| `slip_event` | Yes | bool | — | Always (requires contact) |
| `slip_velocity` | Yes | [2] float | mm/s | Slip detected and velocity measurable |
| `temperature` | Yes | float | °C | Sensor has a temperature channel |
| `manipulation_phase` | No | enum | — | Task annotation available |
| `contact_region` | No | enum | — | Region taxonomy available |
| `texture_class` | No | enum | — | Texture labelling done |
| `object_deformation` | No | enum | — | Deformation observable |

**Missing-value rules apply to every row:** `0.0` means a measured zero, `null` means not measured, `false` means confirmed absent. A producer must never substitute one for another.

---

*TLabel is released under the MIT License. This whitepaper is licensed CC BY 4.0.*
*The normative specification (159 clauses, V3.0) is maintained separately; where this document and the specification disagree, the specification governs.*

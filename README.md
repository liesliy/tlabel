# TLabel

**A Sensor-Agnostic Tactile Data Annotation Toolkit and Format Standard**

[![PyPI](https://img.shields.io/pypi/v/tlabel)](https://pypi.org/project/tlabel/)
[![Tests](https://github.com/liesliy/tlabel/actions/workflows/tests.yml/badge.svg)](https://github.com/liesliy/tlabel/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Downloads](https://img.shields.io/pepy/dt/tlabel)](https://pepy.tech/projects/tlabel)
[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.22227846.svg)](https://doi.org/10.5281/zenodo.22227846)
[![中文文档](https://img.shields.io/badge/README-中文-red)](README_CN.md)

TLabel is a cross-sensor tactile annotation schema built on explicit capability declarations and conformance levels. It lets heterogeneous tactile sensors — regardless of operating principle — produce compatible annotations in one shared structure while preserving their unique strengths.

> **TL;DR** — The Unicode for tactile data: one standard schema, every sensor.

## Why TLabel?

Tactile datasets today ship as raw sensor signals without semantic annotations. Each sensor type demands its own ad-hoc processing, and results from different sensors cannot be compared or fused. TLabel addresses this by:

- **Standardizing annotations** — 8 core fields covering contact, geometry, force, slip, and temperature, plus 4 optional extensions
- **Declaring capabilities** — each adapter explicitly states which fields it can and cannot annotate
- **Stratifying conformance** — Structural / Core / Extended levels ensure every sensor participates at its appropriate information density; only Core or Extended may claim conformance
- **Enabling cross-sensor comparison** through a shared output format

## Quick Start

### Install

```bash
pip install tlabel
```

### Load and explore data

```python
import tlabel

# Load tactile data (auto-detects sensor format)
data = tlabel.load("path/to/sensor_data.pkl")

# Or try the built-in demo — no files needed
data = tlabel.demo("gelsight")

# Inspect annotation metadata
print(data.describe())
```

### Interactive annotation (Jupyter)

```python
data.review()  # Bilingual annotation panel (Chinese / English)
```

### Export to training formats

```python
data.export("output.json")              # TLabel v3.0 spec JSON (sole export path)
data.export_ftp1("output.zarr")         # FTP-1 Zarr for foundation models

from tlabel.converters import tlabel_to_lerobot
tlabel_to_lerobot(data, "lerobot_episode/")  # LeRobot (writes back in place)
```

### CLI

```bash
tlabel list                       # List all registered adapters
tlabel info gelsight              # Adapter details & compliance level
tlabel validate data.json         # Schema compliance check
```

### Optional dependencies

```bash
pip install tlabel[gelsight]      # GelSight / DIGIT (.pkl)
pip install tlabel[paxini]        # PaXini PXCap (.h5)
pip install tlabel[daimon]        # Daimon DM-TacClaw (.parquet)
pip install tlabel[ftp1]          # FTP-1 export (zarr)
pip install tlabel[all]           # Everything
```

## Schema — 8 Core Fields, 3 Conformance Levels

TLabel V3.0 defines **8 core fields** and 4 optional extension fields. Three levels describe how much of the specification a dataset actually satisfies:

| Level | What is checked | Conformance |
|-------|-----------------|-------------|
| **Structural** | Keys, types, and unit codes only | **Not** a conformance level (TL-10.2-2) |
| **Core** | Structural + capability/value/status consistency, value-level provenance, measurement context, coordinate semantics, extension container shape, multi-instance and time semantics | ✅ Conformant |
| **Extended** | Core + every `sensor_specific` entry fully structured (5-key form, TL-9.5-3) | ✅ Conformant |

**Core fields (8):** `contact` · `contact_centroid` · `normal_force` · `force_vector` · `torque_vector` · `slip_event` · `slip_velocity` · `temperature`

**Extension fields (4):** `manipulation_phase` · `contact_region` · `texture_class` · `object_deformation`

**Deprecated in V3 (3):** `force_magnitude` · `confidence` · `compliance_level` — still parseable so older data loads, but no longer part of the core contract. `force_magnitude` was the *resultant* magnitude, not the normal force |F·n|; `confidence` and `compliance_level` have no V3 equivalent.

Field definitions and design rationale → [Whitepaper §4](docs/whitepaper.md)

## Supported Sensors

**Dataset Adapters** (offline, 13): GelSight/DIGIT · Daimon DM-TacClaw · PaXini PXCap · UniVTAC (legacy `*_gsmini` and new `*_tactile` HDF5 layouts) · TacQuad/AnyTouch · VTouch · ToucHD-Force/AnyTouch 2 · YCB-Slide · SynTouch BioTac · Tashan TS-F-A · XELA uSkin/UniTac-NV · Grabette · SharpaDex

**Real-time Adapters** (hardware, 2): PaXini GEN3 · Daimon DM-Tac

Run `tlabel info <adapter>` to see which core fields a given adapter declares, and `tlabel validate <file>` to see what level a dataset actually reaches.

Adding a new sensor takes ~30 min — fork [contrib/adapter-template/](contrib/adapter-template/)

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Layer 1: Schema                                │
│  8 core fields + 3 conformance levels           │
├─────────────────────────────────────────────────┤
│  Layer 2: Adapters                              │
│  DataAdapterBase │ SensorAdapterBase             │
│  (15 built-in: 13 dataset + 2 real-time)        │
├─────────────────────────────────────────────────┤
│  Layer 3: Downstream                            │
│  Feature derivation · Augmentation · Export      │
│  PredictEngine · FTP-1 · LeRobot · JSON (V3)   │
└─────────────────────────────────────────────────┘
```

## LeRobot Integration

TLabel provides bidirectional converters for [LeRobot](https://github.com/huggingface/lerobot) format, enabling seamless integration with the LeRobot ecosystem.

### LeRobot → TLabel

Convert LeRobot parquet data to TLabel for annotation and quality assessment:

```python
from tlabel.converters import lerobot_to_tlabel

# Load LeRobot episode and convert to TLabel
data = lerobot_to_tlabel("path/to/lerobot_episode/")

# Review and annotate
data.review()  # Interactive bilingual annotation panel

# Export annotated data
data.export("annotated_tlabel.json")
```

### TLabel → LeRobot

Convert TLabel annotations back to LeRobot format for training:

```python
from tlabel.converters import tlabel_to_lerobot

# Convert TLabel annotations to LeRobot parquet format.
# Pass the TLabelData object directly — no need to write a JSON file first.
tlabel_to_lerobot(
    data,
    "path/to/lerobot_episode/",
    tactile_field="observation.tactile",
)
```

### Complete Example

```python
import tlabel
from tlabel.converters import lerobot_to_tlabel, tlabel_to_lerobot

# 1. Load LeRobot data
lerobot_data = lerobot_to_tlabel("my_robot_episode/")

# 2. Review and annotate (optional)
lerobot_data.review()

# 3. Export to TLabel format for inspection
lerobot_data.export("tlabel_annotations.json")

# 4. Convert back to LeRobot format (with annotations)
tlabel_to_lerobot(lerobot_data, "my_robot_episode/")
```

### Requirements

```bash
pip install tlabel[lerobot]  # or: pip install pyarrow
```

## Citation

```bibtex
@software{tlabel2026,
  title  = {TLabel: A Sensor-Agnostic Tactile Data Annotation Toolkit and Format Standard},
  author = {Wu, Sheng and Luo, Xi},
  year   = {2026},
  url    = {https://github.com/liesliy/tlabel}
}
```

## Documentation

| Document | Description |
|----------|-------------|
| [Specification v3.0](docs/spec/tlabel-spec-v3.md) | **Normative.** The complete standard: 8 core fields, 4 optional extensions, 3 conformance levels |
| [Conformance vectors](tests/conformance/cases.yaml) | Language-agnostic test vectors, 26 cases in 6 categories. Any implementation can run them |
| [Whitepaper](docs/whitepaper.md) | Why V3 looks the way it does — design rationale and the three failures behind it |
| [中文白皮书](docs/whitepaper_zh.md) | 中文版白皮书 |
| [Design Document](docs/DESIGN.md) | Architecture and layering (V2.1-era; schema superseded by V3.0) |
| [中文文档](README_CN.md) | Chinese README |

## Contributing

TLabel is designed to be extensible. Add your sensor in ~30 minutes:

1. Fork [contrib/adapter-template/](contrib/adapter-template/)
2. Subclass `DataAdapterBase` or `SensorAdapterBase`
3. Submit a PR or publish as a standalone package

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## License

MIT © 2026 Niuxiu Tech

---

<p align="center">
  <strong>TouchLabel AI</strong> — Tactile Data Annotation Infrastructure<br>
  <a href="https://github.com/liesliy/tlabel">GitHub</a> ·
  <a href="https://pypi.org/project/tlabel/">PyPI</a> ·
  <a href="https://discord.gg/2ab8EWaBM">Discord</a><br>
  <a href="https://www.niuxutech.com">Niuxiu Tech</a> · Hangzhou, China
</p>

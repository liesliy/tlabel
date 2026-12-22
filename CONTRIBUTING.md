# Contributing to TLabel

Thank you for your interest in contributing to TLabel! As an open tactile data standard, TLabel relies on community contributions — especially new sensor adapters.

## How to Contribute

### Reporting Issues
- Use [GitHub Issues](https://github.com/liesliy/tlabel/issues) for bug reports and feature requests
- For Schema change proposals, please open a discussion first — Schema changes follow an RFC process

### Contributing a New Sensor Adapter

This is the most valuable type of contribution. If you have a tactile sensor that
TLabel does not support yet, you can write an adapter.

#### Steps

1. **Fork** this repository
2. **Read** the [Specification v3.0](docs/spec/tlabel-spec-v3.md) — chapters 5–8 cover
   the semantic fields, capability declaration, and coordinate frames. The
   [Design Document](docs/DESIGN.md) explains the three-layer architecture.
3. **Implement** your adapter by subclassing `SensorAdapterBase`:

```python
from tlabel.adapters import SensorAdapterBase
from tlabel.core.schema import TLabelSchemaV2


class MySensorAdapter(SensorAdapterBase):
    """Adapter for the MySensor tactile sensor."""

    default_compliance_level: str = "L1"

    @property
    def name(self) -> str:
        return "mysensor"

    @property
    def supported_extensions(self):
        return [".csv"]

    def extract_schema(self, raw_frame) -> TLabelSchemaV2:
        """Map one raw frame onto the 14-field internal model.

        ``None`` means "not measurable". Never write 0 for a missing
        measurement — 0 is a real reading (zero force), None is the absence
        of one.
        """
        return TLabelSchemaV2(
            contact=bool(raw_frame["contact"]),          # None = cannot tell
            slip_event=bool(raw_frame["slip"]),
            contact_centroid=raw_frame.get("centroid"),  # [x, y]; required if contact
            force_magnitude=raw_frame.get("fz"),         # N — normal component only
            force_vector=raw_frame.get("force_vec"),     # [Fx, Fy, Fz] in N
            temperature=raw_frame.get("temp_c"),
            # Everything you cannot measure stays None.
            torque_vector=None,
            slip_velocity=None,
            contact_region=None,
            manipulation_phase=None,
            texture_class=None,
            object_deformation=None,
        )
```

4. **Add tests** in `tests/adapters/test_my_sensor.py`
5. **Add a demo file** under `examples/` showing your adapter's output
6. **Submit a Pull Request** with the adapter, its tests, and a short note on what
   your sensor can and cannot measure

#### Key rules

- **`None`, not `0`, for unsupported fields.** Zero is a valid measurement; `None`
  means "this sensor cannot measure it". This is the fix for the old PaXini
  7-dimension-as-zero problem.
- **Do not inflate the conformance level.** `default_compliance_level` is an internal
  self-assessment. The level that lands in the exported record is computed by the
  validator from the record's own `capabilities` and `field_status` (TL-10.2-4) —
  declaring a level the data has not earned does not make it so.
- **Use the field names from `TLabelSchemaV2` exactly.** No custom fields in the core
  annotation; sensor-specific data goes into `raw_sensor_values`.
- **One adapter per sensor type.** If your sensor is close to an existing one,
  consider extending that adapter instead.

### Schema Changes

TLabel's Schema (Layer 1) is intentionally stable. Changes require:
1. Open a GitHub Discussion proposing the change
2. Community review period (minimum 2 weeks)
3. If accepted, an RFC document is drafted
4. Schema version is bumped (semver)

### Code Style
- Python: follow existing style, use type hints
- Commit messages: [Conventional Commits](https://www.conventionalcommits.org/) format
- All PRs must pass CI (lint + tests across Python 3.9-3.12)

## Questions?
Open a [GitHub Discussion](https://github.com/liesliy/tlabel/discussions) or contact us at luoxi@touchlabelai.cn.

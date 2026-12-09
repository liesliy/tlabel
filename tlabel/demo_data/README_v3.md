# demo_v3_minimal.json —— 一份能跑过 `assess()` 的最小 V3 数据

```python
import json, tlabel

ds = json.load(open("demo_v3_minimal.json"))
r = tlabel.assess(ds)

print(r.achieved_level)   # extended
print(r.conformant)       # True
print(len(r.errors))      # 0
```

一帧、3 个字段有值、5 个字段明确「不支持」。就这样，`extended` 级。

**这份文件存在的理由**：它不是玩具，是踩坑记录。我们按正本写一份「看起来对」的数据，
改了 **5 轮**才让它过。每一轮的错误都记在下面——你大概率会踩同样的坑。

---

## 为什么每个字段长这样

### ① `capabilities` 必须声明全部 8 个核心字段，不能只写有值的

```json
"capabilities": {
  "contact": true,
  "contact_centroid": true,
  "normal_force": true,
  "force_vector": true,
  "torque_vector": false,        ← 没有也要写 false
  "slip_event": true,
  "slip_velocity": false,        ← 没有也要写 false
  "temperature": false           ← 没有也要写 false
}
```

**第一次踩的坑**：只写了有值的 3 个，报了 6 个 `KEY_MISSING TL-7.1-1`。

**为什么必须全写**：省略和「没有这个能力」是两件事。省略意味着「我不知道这个传感器
有没有」，`false` 意味着「确定没有」。下游要区分这两种情况——前者可能该重新读一遍
设备规格，后者可以直接把整列排除。

---

### ② `normal_force` 是直接测量，必须声明 `measurement_axis`

```json
"normal_force": {
  "type": "direct_measurement",
  "sensor_or_channel_id": "ch0",
  "measurement_axis": "sensor_3d.z",          ← 必须有
  "normal_reference": "sensor_surface_nominal"
}
```

**踩的坑**：`normal_reference` 的合法值是
`{sensor_surface_nominal, contact_interface_local, measurement_axis}`。
我猜过 `sensor_normal`，报 `ENUM_INVALID TL-5.3-8`。

**为什么**：法向力是 `|F·n|`，不给 `n` 就没法验证这个数是不是法向分量。
TL-5.3 允许校验器自己算一遍再对照（`_normal_force_is_norm`），但前提是知道轴在哪。

---

### ③ 有 `contact_centroid` 就必须声明 `centroid_method`

```json
"contact_centroid": {
  "type": "direct_measurement",
  "sensor_or_channel_id": "ch0",
  "centroid_method": "pressure_weighted",      ← 必须有
  "weighting_quantity": "normal_force"         ← pressure_weighted 时必须有
}
```

合法值只有 `{geometric, pressure_weighted}`。

**为什么**：两种方法算出来的质心不一样，甚至可能差几毫米。不声明方法，
两个传感器的质心数据没法比较——而这正是 TLabel 存在的意义。

**另一个坑**：`contact_centroid` 的单位是 **mm**，不是 m。
填 `[0.01, 0.02]` 表示 0.01 毫米，不是 1 厘米。

---

### ④ 派生字段（`derived_measurement`）必须声明 `input_refs`

```json
"contact": {
  "type": "derived_measurement",
  "method_id": "contact_threshold_v1",
  "input_refs": ["normal_force", "contact_centroid"]   ← 必须有
}
```

**踩的坑**：写了 `"type": "derived"`（少 `_measurement`），报
`PROVENANCE_TYPE_FORBIDDEN TL-9.3-1`。合法值只有 5 个：
`{direct_measurement, derived_measurement, externally_supplied,
  human_annotation, model_inference}`。

**为什么要有 `input_refs`**：`contact` 不是测出来的，是算出来的。
不给输入，下游没法复现，也没法判断这个阈值在你的传感器上是否适用。

---

### ⑤ 向量字段必须引用坐标系，坐标系声明必须答六项

```json
"frames_of_reference": [
  {
    "frame_id": "contact_plane",
    "dimension": 2,                    ← 必答 ①
    "frame_type": "sensor_local",      ← 必答 ②
    "handedness": "right",             ← 必答 ③
    "axes": {"x": "...", "y": "..."},  ← 必答 ④（每根轴都要说明含义）
    "reference_object": "sensor 表面"  ← 必答 ⑤
  }
]
```

第六项是 `frame_id` 本身。

**踩的坑**：第一次只写了 `name / parent / transform / handedness / up_axis / units`，
报了 `FRAME_NOT_DECLARED TL-8.1-1`——`force_vector` 找不到坐标系。

**为什么六项缺一不可**：正本的原文是「缺任何一项，下游就得猜——猜出来的坐标系比
没有坐标系更危险，因为它看起来是确定的」。

**一个便利**：`frames_of_reference` 里 2D 坐标系只有一个、3D 也只有一个时，
桥接层会自动把 `contact_centroid_frame` / `force_vector_frame` 填上。有歧义时
一律留空并报错——不猜。

---

## 字段值速查

| 字段 | 单位 | 说明 |
|---|---|---|
| `contact_centroid` | **mm** | 不是 m |
| `normal_force` | N | 法向分量 `\|F·n\|`，不是合力模长 |
| `force_vector` | N | 3 维 |
| `torque_vector` | N·m | 必须声明参考点 |
| `slip_velocity` | mm/s | 2 维，轴必须在接触切平面内 |
| `temperature` | °C | |

---

## 这份数据**没有**的东西

- **`field_status` 里没有 `contact` / `normal_force` 的条目** —— 有值的字段不该有条目。
  `field_status` 只回答「为什么没有值」。
- **没有 `compliance_level`** —— 等级从 `capabilities` 和 `field_status` 算出来
  （TL-10.2-4）。存成字段就有两个真相源。
- **没有 `confidence`** —— 同理，弃用。
- **没有 `primitive_annotations`** —— primitive 是 Layer 3 派生，不属于 TLabel（TL-1-5）。

---

## 想改它做实验？

```python
import json, copy, tlabel

ds = json.load(open("demo_v3_minimal.json"))

# 试试：把 torque_vector 说成能测，但值仍然是 null、状态仍是 unsupported
bad = copy.deepcopy(ds)
bad["capabilities"]["torque_vector"] = True
r = tlabel.assess(bad)
for f in r.errors:
    print(f.code, f.clause, f.path, f.message)
# → UNSUPPORTED_WITH_CAPABILITY TL-7.3-4 frames[0].torque_vector
#   能力声明 torque_vector=true，却把缺失归因为 unsupported
```

**这就是 TLabel 的校验在干的事**：不是查格式，是查「你说的和你给的对不对得上」。
你说能测力矩，那就必须给出力矩，或者给出「为什么这次没测到」的**可恢复**理由
（`not_acquired` / `invalid`）。`unsupported` 是「我没这个能力」，和你刚说的
`true` 直接矛盾。

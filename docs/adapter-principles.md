# 适配器编写原则

> 写给写 adapter 的人。它只回答一个问题：**什么叫做对了。**
>
> 这份文档不是教程。教程讲「怎么接一个新传感器」（见 `tutorial-*.md`），
> 这份讲「接完之后，凭什么说这个转换是成立的」。

---

## 0 一句话

**适配器不是「把数据翻译成 TLabel」，是「证明这份数据确实是 TLabel 定义的那个物理量」。**
**证明不了，就写证明不了——不要填一个看起来像的数。**

标准之所以是标准，是因为第三方**不读我们的 Python 源码**也能正确解释数据。
一个字段填了值，就意味着我们向全世界断言：这个数是这个名字、这个单位、这个含义。
填错不是 bug，是**伪造了一份证据**。

---

## 1 三条铁律

### 铁律一：单位必须和字段定义一致

字段名后面括号里的单位，就是它的语义边界。
`normal_force` 写的是 `(N)`，填进去的就必须是牛顿——**不是归一化值，不是原始读数，不是比例**。

换算不了怎么办？见铁律三。

### 铁律二：语义必须和字段定义一致

「能算出一个数」不等于「有能力产出这个字段」。

- `normal_force` 是**沿接触法向的力分量**，不是 `‖F‖ = √(Fx²+Fy²+Fz²)`。两者只在切向分量为零时才相等。
- `contact_centroid` 是**毫米级的二维物理位置**，不是像素索引，也不是 0–1 归一化坐标。
- `object_deformation` 是**物体形变**，不是图像 RMS，不是压力均值。

### 铁律三：测不到就说测不到，不要填 0

三种状态，语义完全不同，**不得互相替代**：

| 写法 | 含义 | 例 |
|---|---|---|
| `0.0` | **测到了，值是零** | 未接触时的法向力确实是 0 N |
| `None` | **测不到 / 给不出判断** | 这个传感器没有温度通道；这帧图像全黑算不出质心 |
| `False` | **确定没有** | 确定没接触、确定没滑移 |

把 `None` 写成 `0.0`，等于告诉下游「我测到了零」。
下游会把它当真实观测参与统计、参与训练。**这比报错危险得多——报错会停，伪造不会。**

---

## 2 标准是什么：14 维字段对照表

写 adapter 时，把这张表贴在旁边。

| 字段 | 类型 | 单位 | 语义边界 |
|---|---|---|---|
| `contact` | bool / None | — | 三态。`None` = 无法判断 |
| `slip_event` | bool / None | — | 三态。`None` = 无滑移判据 |
| `contact_centroid` | `[x, y]` | **mm** | 二维物理位置。**不是像素，不是归一化** |
| `force_magnitude` | float | **N** | V2 名，对应 V3 的 `normal_force` |
| `normal_force` | float | **N** | 沿接触法向的力分量，**不是 ‖F‖** |
| `force_vector` | `[Fx, Fy, Fz]` | **N** | 三分量 |
| `torque_vector` | `[Mx, My, Mz]` | **N·m** | 三分量 |
| `slip_velocity` | `[vx, vy]` | **mm/s** | 二维速度 |
| `object_deformation` | float | **mm** | 物理形变，不是图像特征 |
| `temperature` | float | **°C** | 温度 |
| `confidence` | float | — | 0–1 |
| `compliance_level` | str | — | L1–L4，派生值不存储语义 |
| `manipulation_phase` | enum | — | 阶段枚举 |
| `contact_region` | enum | — | 已降级为扩展（七值不同轴） |
| `texture_class` | enum | — | 已降级为扩展（语义不互斥） |

**V2 与 V3 的差距要心里有数**：V3 把 `contact_centroid` 收紧到毫米，并明确
「不能从像素转毫米的，必须设 `null` + `unsupported`，像素坐标可存 `sensor_specific`」。
当前 V2 实现普遍输出归一化坐标（见 §4 案例 3），这是 V3 落地时最大的一处不兼容。

---

## 3 三道闸门

任何字段要填值，必须连过三关。**任何一关不过，就不填。**

### 闸门一：语义成立吗

问自己：**这个数的物理含义，是不是就是这个字段名字所定义的那个量？**

不是 → 不许填。

> 判据来自 V3.0 规范 TL-7.1-3：能力声明为 `true`，断言的是「能产出符合该字段语义定义的值」，
> 而不仅仅是「能算出一个数」。
>
> 规范原文举的反例：YCB-Slide 能算出形变图像的 RMS，但这不等于它有输出毫米级物体形变的能力。
> 把「能算出一个数」当作「有能力产出符合语义的值」，正是 V2 里代理量混入核心字段的根源。

### 闸门二：来源能归类吗

V3 定义五类来源，**没有第六类**：

| 类型 | 含义 | 必须附带 |
|---|---|---|
| `direct_measurement` | 传感器作为测量通道的直接输出 | 通道标识、标定记录 |
| `derived_measurement` | 由其他物理量确定性计算 | `method_id` + 版本 |
| `model_inference` | 模型推断 | `method_id` + 模型版本 |
| `human_annotation` | 人工标注 | `annotator_id` |
| `externally_supplied` | 外部数据源 | 来源标识 + 版本 |

> TL-9.3-1：**There is no "proxy" provenance type.** 一个既不是测量、不是派生、
> 不是推断、不是标注、也不是外部供给的值，**不得放进核心字段**。

**这里有个容易搞错的地方**：厂商校准曲线、内部信号处理，**都算 `direct_measurement`**。
判据不是「有没有经过计算」，而是——

> 传感器作为测量通道给出的，是直接测量；adapter 在更高层对已有数据二次推算的，是派生。

归不进五类 → 进 `sensor_specific`，且按 TL-9.5-6 标 `unit: "1"` + `definition` 写明「物理意义未确定」。
**不许给它安一个物理单位。**

### 闸门三：缺的时候说得清吗

- 能力 `false` → 值必须是 `null`（TL-7.3-1）
- 能力 `true` + 值 `null` → **必须**带可用性状态（TL-7.3-2）
- **禁止**用 `0`、`false`、空数组、空字符串表示「未测量」（TL-4.5-2）

可用性状态六选一：

| 状态 | 含义 |
|---|---|
| `not_acquired` | 有能力，但这帧没采集到 |
| `invalid` | 采集了但无效（饱和、越界、校验失败） |
| `unsupported` | 这个生产者没这个能力 |
| `unknown_for_migration` | 旧数据无法判断，**仅迁移工具可用** |
| `not_annotated` | 采到了但标注没做完 |
| `not_applicable` | 这帧这个字段无意义（如未接触时的质心） |

### 还有一条反直觉的：能派生就不存

如果这个值能由已有字段算出来，**不要存储，给派生函数**。
`compliance_level` 就是这么处理的。存储冗余值会带来不一致风险。

---

## 4 真实错误案例库

以下全部来自本项目真实修过的 bug，不是假设。

### 案例 1：单位差了 50 倍（`paxini_gen3`）

```python
# 错
force_mag = min(float(total_force_n) / 50.0, 1.0)  # "归一化"
# 对
force_mag = float(total_force_n)
```

`schema.py` 明写 `force_magnitude` 是「法向力(N)」，SDK 给的 `total_force_n` 本来就是标定牛顿值。
多除一次 50，让 5 N 变成 0.1，和 gelsight 的 ‖F‖、sharpadex 的 18.0 N 差 50 倍，
跨传感器聚合直接失去意义。

**为什么没被发现**：那格测试唯一的断言是 `is not None`。改成牛顿值后全量 1116 个测试全绿——
**说明没有任何测试锁定过 0.1**。

> 教训：`is not None` 不是测试，是占位符。

### 案例 2：纵坐标被写成常量（`univtac`）

```python
# 错：y 读不到就补 0.0
schema.contact_centroid = [float(centroid_x), 0.0]
# 对：两个分量齐才组点
if centroid_x is not None and centroid_y is not None:
    schema.contact_centroid = [float(centroid_x), float(centroid_y)]
```

三处「算不出就填 0.0」叠加：`from_tlabel_v1` 只给 `centroid_x` 时补 `[x, 0.0]`；
`extract_schema` 的 dict 分支读不到 `sensor_specific` 里的 `centroid_y`；`_compute_centroid` 在 mask 全空时返回原点。

结果：真实 57 帧数据 `y` 恒为 `0.0`，修复后 `y ∈ [118.24, 120.75]`。

**这个案例还有第二层问题**：修好后的坐标是 `[159.83, 120.25]`，这是**像素**，不是毫米。
按 V3 的 TL-5.2-2，不能转毫米就必须设 `null` + `unsupported`，像素坐标存进 `sensor_specific`。
「算对了」和「单位对了」是两件事。

### 案例 3：同一个错误在多个 adapter 里重复（系统性）

```python
gelsight.py:319       contact_centroid=[float(centroid_x), 0.5] if contact else None
tacquad.py:396        contact_centroid=[float(centroid_x), 0.5] if contact else None
ycb_slide.py:297      contact_centroid=[float(centroid_x), 0.5] if contact else None
paxini_gen3.py:180    contact_centroid=[float(centroid_x), 0.0] if contact else None
paxini_dataset.py:84  contact_centroid=[float(centroid_x), 0.0] if contact else None
```

**五个 adapter 的 y 分量是硬编码常量**，两个填 `0.0`、三个填 `0.5`。
同一个「不知道 y 在哪」，一家说「在原点」，一家说「在正中」。

再加上单位问题（x 是 0–1 归一化，V3 要求 mm），这个字段目前在跨传感器场景下**完全不可比**。

> 教训：修一处 P9 同型，必须 `grep` 全仓库同类模式，不能只修眼前这个。
> 本项目已加了一条静态检查项（S6-5），扫描 12 个连续值/向量字段里
> 「数据缺失却兜底成 0.0」的写法；该检查脚本维护在内部工具目录，不随包发布。

### 案例 4：代理量冒充核心字段（`paxini_dataset`）

```python
"force_magnitude": True,  # 由压力阵列均值映射，非标定牛顿值
"object_deformation": True,  # pressure proxy, not physical deformation
```

注释是诚实的，但 `capabilities: True` 和字段定义冲突。
下游看到 `True` 就会拿去聚合，拿到的是非牛顿值。

更严重的是这两个字段填的是**同一个数**：

```python
"deformation_magnitude": round(nf_mag, 4),
"force_magnitude": round(nf_mag, 4),
```

两个不同名字、同一个值、都不是名字定义的东西。

> 教训：`capabilities` 是布尔表，表达不了「有这个字段但值不可比」。
> 这是 V3 要引入五类来源的根本原因。

### 案例 5：看起来像 bug，其实是故意的

| 现象 | 真相 |
|---|---|
| `tacquad` 的 `force_magnitude` 恒 `None` | **正确**。视觉形变代理不能当力 |
| `tashan_ts_f_a` 的 `slip_event = None` | **正确**。该数据集无滑移判据 |
| `texture_class` 全部 adapter 为 `False` / `None` | **是事实**。这正是它被降级的证据 |
| `_apply_cascade` 用 `is False` 而不是 `if not` | **必须**。`None` 是 falsy，用 `if not` 会把「未知」当「接触结束」 |

**降级不是缩水。** 把不成熟的东西放进扩展容器、写清晋升条件，比硬凑字段数量诚实得多。

---

## 5 导出不是「把 schema 摊平」

导出 CSV/HDF5 时，唯一的原则是：

> **语义等价，不是格式等价。**
> 换容器是允许的，但必须保留：字段名、类型、**缺失状态**、来源、上下文。

这意味着 **把 `None` 写成 `0.0` 是违规的**——丢掉的正是「缺失状态」这一项。

当前 `export/writer.py` 的实际状态：

| 字段 | 处理 | 合规 |
|---|---|---|
| `contact` / `slip_event` | `None if ... is None else float(...)` | ✅ |
| 其余 13 个字段 | `x if x is not None else 0.0` | ❌ 违反 TL-4.5-2 |

**但改它不是改一个 `else 0.0` 的事。** CSV 天生表达不了三态：空单元格读进来，
下游分不清「没测」「解析失败」「这行本来就短」。要合规必须配 sidecar：

| 方案 | 缺失怎么表示 | 可用性写哪 |
|---|---|---|
| CSV + metadata.json | 空单元格 | episode 级字段可用性表 |
| CSV + 每帧状态列 | 空单元格 | 每个字段配一列 `xxx_status` |
| HDF5 | NaN + attribute | 每个 dataset 挂 attribute |

三件事必须同时定下来，否则改了就是给下游埋坑。

---

## 6 提交前自查清单

新写或修改 adapter 后，逐条打勾。**任何一条答不上来，就不要提交。**

**单位**
- [ ] 每个填值的字段，单位是否和 §2 表格一致？
- [ ] 有没有「除以量程」「归一化到 0–1」这类操作残留在核心字段里？
- [ ] `contact_centroid` 是 mm 吗？如果只有像素，是不是应该设 `null`？

**语义**
- [ ] 每个 `True` 的能力，产出的值是否真符合该字段定义，而不只是「能算个数」？
- [ ] 有没有用 `‖F‖` 冒充 `normal_force`？
- [ ] 有没有用图像特征冒充 `object_deformation`？

**缺值**
- [ ] 所有「算不出」的分支，返回的是 `None` 而不是 `0.0` / `0.5` / 原点？
- [ ] 有没有把「不知道」硬编码成某个常量坐标？
- [ ] 多分量字段（向量、点）是否做到「分量齐才组值」？

**来源**
- [ ] 这个值属于五类来源的哪一类？归不进去的，进 `sensor_specific` 了吗？
- [ ] 派生值声明 `method_id` 了吗？

**测试**
- [ ] 断言是数值比较（`abs(x - expected) < 1e-6`），还是只写了 `is not None`？
- [ ] 有没有一条测试，在值被填成 `0.0` 时会失败？
- [ ] 修 P9 同型时，`grep` 过全仓库同类模式了吗？

**最后一条**
- [ ] 如果第三方只拿到导出的数据、不读我的源码，他能正确解释每个字段吗？

---

## 7 条款出处

本文的原则不是新定的，全部来自 V3.0 规范：

| 主题 | 条款 |
|---|---|
| 缺失的表达 | §4.5 TL-4.5-1 ~ 3 |
| `contact_centroid` 单位 | §5.2 TL-5.2-2 |
| `normal_force` 语义 | §5.3 TL-5.3-1 ~ 11 |
| 能力声明 | §7.1 TL-7.1-1 ~ 3 |
| 可用性状态 | §7.2 TL-7.2-1 ~ 5 |
| 能力/值/状态一致性 | §7.3 TL-7.3-1 ~ 4 |
| 来源类型 | §9.3 TL-9.3-1 ~ 4 |
| 派生特征容器 | §9.5 TL-9.5-1 ~ 6 |
| 序列化等价 | §10.1 TL-10.1-1 ~ 3 |

> **状态说明**：V3.0 规范尚未随 PyPI 包发布，当前仓库实现是 V2.1。
> 本文描述的是 V3 的判定标准，用于指导 adapter 往正确方向写；
> 文中的「V2 与 V3 差距」标注了现状不一致之处，迁移工作按路线文档推进。

---

*最后更新：2026-12-02*

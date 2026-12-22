# TLabel 标准 v3.0 — 跨传感器触觉语义标准

| 项 | 内容 |
|---|---|
| 文件编号 | TLabel-SPEC-3.0.0 |
| 版本 | 3.0.0 |
| 状态 | 发布 |
| 日期 | 2026-12-09 |
| 参考编码 | JSON（UTF-8） |

**本文件是 TLabel 标准的完整定义。** 它自包含：一个实现者只需本文件，即可独立开发出生产者、消费者、校验器、序列化器与适配器，无需阅读任何其他文档、源代码或内部记录。

凡实现与本文件冲突，**实现是错误的**。修正方向永远是实现向本文件对齐。

---

## 引言

触觉传感器没有共同的语义层。

同一件事——物体压上了传感器——在压力阵列里是一张压力图，在单轴力传感器里是一个牛顿值，在视觉触觉传感器里是一段形变影像，在电子皮肤里是几十个 taxel 的电阻变化。物理原理不同，数据结构差异更大。

下游要拿这些数据做训练、比较、聚合，必须先回答一个问题：**这个数代表什么？** 没有共同语义时，这个问题只能靠读每个传感器厂商的文档和每个适配器的源代码来回答——这正是触觉数据集难以复用的根本原因。

TLabel 定义这一层语义。它不规定传感器如何工作，不规定信号如何采集，也不规定数据存成什么文件；它规定的是：当一个数据集声称某字段等于某个值时，这个值意味着什么、在什么条件下成立、缺失时如何表达、来源如何追溯。

标准化的目标不是让所有传感器产生相同的字段，而是确保**相同字段在不同传感器的数据中表达相同的事情**。

由此有三条取舍原则：

- 不为了提高覆盖率而降低字段的物理含义要求
- 不为了让字段数量看起来完整，就把尚未成熟的分类概念定为核心
- 每一条要求都应能回答同一个问题：**这会让没有参与开发的第三方更容易独立实现吗？** 不能的，不写入

---

## 1 范围

### 1.1 适用范围

本规范适用于：

- 触觉传感器数据集的数据交换格式
- 触觉数据的标注产物格式
- 触觉数据集的质量评估输入
- 跨传感器数据的比较与聚合

本规范**不适用于实时控制回路**。数据格式不是控制协议。

> **[TL-1-1]** This specification applies to datasets, annotations, and evaluation inputs. It MUST NOT be cited as the definition of a real-time control protocol.

### 1.2 适用对象

本规范约束三类主体：

| 主体 | 定义 | 受约束的行为 |
|---|---|---|
| **生产者（producer）** | 把原始传感器数据或数据集映射为 TLabel 记录的组件（adapter、导出器、标注工具） | 必须满足第 4–9 章的全部 MUST |
| **消费者（consumer）** | 读取 TLabel 记录的下游组件（模型、数据加载器、转换器） | 不得假设本规范未保证的性质 |
| **校验器（validator）** | 检查 TLabel 记录或生产者符合性的组件 | 必须实现第 10.3 节的四层校验，并按 10.5 报错 |

> **[TL-1-2]** A component that produces TLabel records MUST satisfy every MUST clause applicable to it. A component that only reads TLabel records is a consumer and MUST NOT be held to producer obligations.

> **[TL-1-3]** A validator MUST report which conformance level it checked (see 10.2). A validator that performs only structural checks MUST NOT be presented as a TLabel conformance validator.

### 1.3 不适用范围

本规范**不定义**，且**不得被解释为定义**：

- 任何特征提取方法、模型或任务特定特征向量。这类产物属于第 1.4 节的 **Layer 3（下游派生）**，明确在标准之外
- 传感器特定的阈值、标定流程，或适配器内部的信号处理算法
- 序列化规则（第 10 章）之外的存储引擎、传输协议或文件系统布局

> **[TL-1-4]** TLabel standardizes **what the data means**, not **how it is computed**. Any statement that attributes a task-specific feature vector to the TLabel schema itself is non-conformant with this specification.

**这一条为什么必须是规范性条款**：一旦对外说「TLabel 是 N 维特征」，下游会以为本规范承诺了一个特定的特征空间。这不是措辞问题，是标准边界的错误声明。

### 1.4 三层架构

| 层 | 名称 | 内容 | 稳定性 |
|---|---|---|---|
| **Layer 1** | Schema | 本规范第 5 章的 **8 个核心字段** + 第 6 章的非核心字段 | 极稳定。变更需要 MAJOR 版本号 + 修订本文 |
| **Layer 2** | Adapter | 把原始数据映射到 Layer 1 的组件 | 可频繁迭代，不受版本约束 |
| **Layer 3** | Derivation | 任务特定的特征向量 | **不属于 TLabel，不做标准化** |

> **[TL-1-5]** A conformant producer MUST emit only Layer 1 records. A producer MUST NOT emit Layer 3 feature vectors as part of a TLabel annotation document.

**三层架构划定了「标准管到哪」**：Layer 1 是标准，Layer 2 是标准的实现，Layer 3 是使用者自己的事。任何把 Layer 3 说成标准一部分的表述，都是越界。

---

## 2 规范性引用文件

### 2.1 规范性引用

| 引用 | 版本 | 用途 |
|---|---|---|
| UCUM（Unified Code for Units of Measure） | 2.1 | 单位代码 |
| SOSA/SSN（W3C Semantic Sensor Network Ontology） | W3C Recommendation 2017-10-19 | 可观测量命名映射 |
| REP-103（ROS Enhancement Proposal 103） | 2014-03 | 坐标系约定的**参考**（本规范不强制使用） |

> **[TL-2-1]** The cited editions are normative. A later edition of a cited document does not apply until this specification is revised to reference it.

引用文件与本规范冲突时，以本规范为准。

### 2.2 参照标准（informative）

本规范在职责边界上参照了以下标准。它们**不构成规范性引用**，但决定了本规范**不做什么**。

| 标准 | 它负责什么 | 本规范借用什么 | 本规范不接管什么 |
|---|---|---|---|
| OGC SensorThings API | 物联网观测数据模型与 API | `Thing → Datastream → Observation` 三段式；把 Requirements 与 Conformance Classes 写进正式标准 | 传感器 API、网络通信、数据服务 |
| IEEE 1451 / TEDS | 智能传感器接口与电子数据表 | 设备身份证、校准档案、观测值三者分离 | 硬件接口、TEDS 格式本身 |
| W3C PROV-O | 数据生成与派生关系 | Entity / Activity / Agent 三概念，作为字段级来源的映射目标 | 完整过程链管理 |
| OGC SensorML 3.0 | 传感器与测量过程描述 | 测量过程与测量后转换过程的区分 | 完整过程建模与执行引擎 |
| LeRobot / RLDS | 机器人数据集容器 | 触觉字段在容器中表达什么 | Episode、视频、Parquet 的组织方式 |
| ROS REP-103 / TF | 机器人单位与坐标约定 | SI 单位、右手系、轴命名习惯 | 完整运动学与坐标变换引擎 |

> **[TL-2-2]** 本节所列标准与本规范无规范性依赖关系。列出它们是为了声明职责边界，不是要求实现者安装或遵循它们。

**为什么这一节必须存在**：标准的可信度不仅来自它规定了什么，也来自它明确不规定什么。这六个参照对象各自解决了 TLabel 正在面对的一部分问题；TLabel 的位置是在它们之上做触觉领域的语义层，而不是重新实现它们。

---

## 3 术语和定义

**3.1 核心字段（core field）**
本规范第 5 章定义的 8 个字段。所有符合性等级都要求其键存在。

**3.2 非核心字段（non-core field）**
第 6 章定义的字段。键 MAY 缺失，语义不受本规范完全约束。

**3.3 数据生产者（producer）**
能够产出一个符合字段语义定义的值的能力主体。它可以是传感器硬件、适配器、算法模块，或三者的组合。

> **能力的主体是「最终产出的那个值」，不是中间环节。** 能算出一个数字，不等于有能力产出符合语义的值。

**3.4 能力（capability）**
某数据生产者，在已声明的配置与处理方法下，是否具备产出**符合该字段语义定义**的值的能力。与「这一帧有没有值」是两个不同问题。

**3.5 可用性状态（availability state）**
某字段在某帧没有值时，说明其原因的枚举。

**3.6 接触法向（contact normal）**
接触界面处的法线方向。**不是一个全局固定的方向**，随接触位置与接触几何变化。

**3.7 法向力（normal force）**
力在接触法向方向上的分量大小。**不是力的欧几里得范数。**

**3.8 派生特征（derived feature）**
由原始传感器读数经算法计算得到、但不对应本规范任何核心字段物理量的数值。

**3.9 参考点（reference point）**
力矩的旋转中心。力矩值随参考点变化。

**3.10 数据帧（frame）**
一次采样时刻上的全部字段取值集合。

---

## 4 约定

### 4.1 规范性语言

| 词 | 含义 |
|---|---|
| **MUST / MUST NOT** | 绝对要求。违反即不合规 |
| **SHOULD / SHOULD NOT** | 强烈建议。偏离需有正当理由并记录 |
| **MAY** | 可选 |

本规范中所有以 `[TL-x.y-n]` 标注的段落为规范性条款，条款号全局唯一，编号按章节组织。未标注的段落为解释性说明，不构成要求。

### 4.2 单位

> **[TL-4.2-1]** All physical quantities MUST use the UCUM codes in the table below. A producer MUST NOT store the unit together with the value.

| 量 | UCUM | 说明 |
|---|---|---|
| 力 | `N` | 牛顿 |
| 力矩 | `N.m` | 牛·米（点号分隔，非中点 `·`） |
| 长度 | `mm` | 毫米 |
| 速度 | `mm/s` | 毫米每秒 |
| 时间 | `s` | 秒 |
| 温度 | `Cel` | 摄氏度 |
| 无量纲 | `1` | 不是空字符串，不是 `null` |

上表是核心字段的单位表：核心字段的单位由字段名唯一确定（TL-4.2-2），生产者在数据里不写单位。`sensor_specific` 的键名由生产者自定义，单位无法从键名唯一确定，故其条目各自携带 `unit`（TL-9.5-2），取值按附录 A 的 A-2 表校验。A-2 是上表的扩展，不改变核心字段的单位约束。

> **[TL-4.2-2]** 单位由字段定义固定。生产者 MUST NOT 通过数据集级元数据、文件名或注释改变某字段的单位。

> **[TL-4.2-3]** When a computation combines quantities in different base units (for example, a length in `mm` multiplied by a force in `N` to yield a torque in `N.m`), the producer MUST convert to coherent SI base units before multiplication.

**为什么单位必须从字段名唯一确定**：若允许某字段的单位「可以是像素或毫米」，下游每次读到一个数都要反问「这个 310 是什么」。单位一旦二义，整条数据链的可用性就断了。

### 4.3 数值表示

> **[TL-4.3-1]** All numeric values MUST be finite. `NaN` and `Inf` are not legal values; their meaning is equivalent to missing and MUST be expressed as `null` plus an availability state.

> **[TL-4.3-2]** This specification does not prescribe numeric precision. A producer MAY emit its native precision; a consumer MUST NOT assume a fixed number of decimal places.

### 4.4 键存在性

> **[TL-4.4-1]** All 8 core field keys MUST be present in every serialized frame, even when their value is `null`.

> **[TL-4.4-2]** Absent key and `null` value MUST NOT be treated as equivalent. The former is a format error; the latter is a legal expression of missingness.

**为什么不能允许省略键**：若允许省略，「这个数据集没有温度传感器」和「这个数据集有温度传感器但这一帧没测到」将无法区分。这是两种完全不同的处理：前者整条流排除该字段，后者只是跳过这一帧。

### 4.5 缺失的表达

> **[TL-4.5-1]** A core field whose value is `null` MUST carry an explicit availability state (see 7.2), **except** when its capability is declared `false`, in which case `unsupported` MAY be inferred from the capability declaration alone.

> **[TL-4.5-2]** 生产者 MUST NOT 用 `0`、`false`、空数组或空字符串表示「未测量」。

> **[TL-4.5-3]** A producer MUST NOT express the same missingness twice with contradictory states. When an explicit availability state is present, it MUST agree with the capability declaration.

**TL-4.5-1 的例外**：能力为 `false` 时，能力声明本身已经完整表达了「不支持」，再要求一个状态只是冗余。但一旦写了状态，就必须与能力一致（TL-4.5-3）。

**TL-4.5-3 的判定边界**：「一致」不是「相同」。只有**声称有能力**的状态（`not_acquired` / `invalid` / `not_annotated`）才与 `capability: false` 矛盾——它们的意思是「有本事，这次没拿到」，而能力声明说的是「没这个本事」。`unsupported`、`not_applicable`、`unknown_for_migration` 都不声称能力存在：前者是「不支持」，中者是「这帧无意义」，后者是「不知道当时是什么状态」（TL-7.2）。后三者与 `capability: false` 可以并存——它们只是从不同角度描述同一件事「没有可用值」。校验器不得把这三种状态判为矛盾。

**TL-4.5-2 的完整含义**：`0` 是一个有意义的测量值（零力），`false` 是一个有意义的判断（确定没有接触）。用它们表示「不知道」，等于把「未观测」伪造成「已观测为零」。

---

## 5 核心语义字段

本章定义 8 个核心字段。每个字段按统一模板给出：定义、可观测量、数据类型、单位、坐标要求、条款、缺失规则、词表。

**字段总数：8。** 以下字段经审查**未达到**核心标准，见第 6 章：`manipulation_phase`、`contact_region`、`texture_class`、`object_deformation`。

### 5.1 `contact`

| 项 | 内容 |
|---|---|
| 定义 | 该帧传感器敏感面与物体之间是否存在可检测的接触 |
| 可观测量 | `tactile:ContactPresence` |
| 数据类型 | 三态布尔：`true` / `false` / `null` |
| 单位 | 无 |
| 坐标 | 不适用 |
| 词表 | 闭集 `{true, false, null}` |

> **[TL-5.1-1]** `contact` MUST be `true`, `false`, or `null`.

> **[TL-5.1-2]** `contact` MUST be `true` if and only if detectable contact is present in that frame.

> **[TL-5.1-3]** `contact` MUST be `null` if and only if the producer cannot determine contact presence for that frame. A producer MUST NOT emit `false` to mean "not measured".

> **[TL-5.1-4]** When `contact` is produced by `human_annotation`, `annotator_id` MUST be present in the field's provenance.

> **[TL-5.1-5]** A conformant validator MUST reject a record whose `contact` is not one of the three allowed values.

**可用来源**：`direct_measurement`（接触开关）、`model_inference`（阈值判定，需 `method_id`）、`human_annotation`（人工标注，需 `annotator_id`）。

**为什么是三态**：二态布尔装不下「没有接触判定能力」。强制填 `false` 会让下游把「不知道」当成「没接触」，进而错误地丢弃整段数据。

### 5.2 `contact_centroid`

| 项 | 内容 |
|---|---|
| 定义 | 接触区域在传感器敏感面上的二维位置 |
| 可观测量 | `tactile:ContactLocation` |
| 数据类型 | 数组，恰好 2 个数值 |
| 单位 | **毫米（`mm`）** |
| 坐标 | 必须引用 `dimension = 2` 的坐标系；坐标系键名 `contact_centroid_frame` |
| 词表 | 无 |

> **[TL-5.2-1]** `contact_centroid` MUST be an array of exactly 2 finite numbers.

> **[TL-5.2-2]** `contact_centroid` MUST be expressed in millimetres (UCUM `mm`). A producer MUST NOT emit pixel coordinates, and MUST NOT rely on a dataset-level convention to indicate the unit.

> **[TL-5.2-3]** `contact_centroid` MUST reference a frame declared with `dimension = 2` in `frames_of_reference`. Referencing a three-dimensional frame is a validation error.

> **[TL-5.2-4]** When `contact` is `true`, `contact_centroid` SHOULD be non-null. When `contact` is `false` or `null`, `contact_centroid` SHOULD be `null`.

> **[TL-5.2-5]** A non-null `contact_centroid` MUST declare its `centroid_method`, one of `geometric` or `pressure_weighted`, in the field's provenance.

> **[TL-5.2-6]** When `centroid_method` is `pressure_weighted`, the weighting quantity MUST be declared in the field's provenance.

> **[TL-5.2-7]** A producer that cannot convert from sensor pixels to millimetres MUST set `contact_centroid` to `null` with `unsupported`. Pixel coordinates MAY be preserved in `sensor_specific`.

**为什么必须声明计算方法**：几何中心 `p_c = (1/N)Σp_i` 与压力加权中心 `p_c = Σw_i p_i / Σw_i` 对同一接触区域会给出不同的数。两者都叫 `contact_centroid`，但一个描述「接触斑块的几何位置」，一个描述「压力分布的重心」。不声明方法，下游无法判断这个坐标代表什么。

**为什么像素不能直接填**：像素坐标是传感器内部索引，不是物理长度。没有标定依据就不能假装得到物理坐标。像素值可以保留在 `sensor_specific` 里，但不得占用核心字段。

**为什么第二分量不能填常数**：把二维位置的某一分量硬编码为固定值（如 `0.5` 或 `0.0`），会使二维位置实质退化成一维。这既不反映测量，也无法被下游察觉——数值合法、单位正确、不报错。

### 5.3 `normal_force`

| 项 | 内容 |
|---|---|
| 定义 | 接触法向方向上的力分量的非负大小 |
| 可观测量 | `tactile:NormalForce` |
| 数据类型 | 标量数值 |
| 单位 | **牛顿（`N`）** |
| 坐标 | 标量无坐标，但法向方向必须可确定 |
| 词表 | 无 |

**这不是力的模长。** 力学中 `force magnitude` 的标准含义是 `‖F‖ = √(Fx²+Fy²+Fz²)`，与法向力只在切向分量为零时才相等。

> **[TL-5.3-1]** `normal_force` MUST represent the non-negative magnitude of the force component along the declared contact normal, NOT the Euclidean norm of the force vector.

> **[TL-5.3-2]** A producer MUST NOT compute `normal_force` as `‖F‖ = √(Fx²+Fy²+Fz²)`. This is a validation error even when the resulting number is physically plausible.

> **[TL-5.3-3]** When `normal_force` is derived from `force_vector`, the producer MUST provide a normal unit vector `n` expressed in the same frame as `force_vector`, and compute `normal_force = |F · n|`.

> **[TL-5.3-4]** The vector `n` MUST be normalized such that `| ‖n‖ − 1 | ≤ 1e-3`. A validator MUST reject a declared `n` outside this tolerance. An unnormalized `n` scales the projected force by `‖n‖` and silently corrupts the result.

> **[TL-5.3-5]** When `normal_force` is directly measured, the producer MUST declare the measurement axis in the field's provenance.

> **[TL-5.3-6]** When the contact normal cannot be determined, `normal_force` MUST be `null` with an appropriate availability state. A producer MUST NOT guess the normal direction.

> **[TL-5.3-7]** `normal_force` MUST NOT require the presence of `force_vector`. A sensor that directly measures normal force alone MAY declare the `normal_force` capability without `force_vector`.

> **[TL-5.3-8]** The declared `normal_reference` MUST be one of `sensor_surface_nominal`, `contact_interface_local`, or `measurement_axis`.

> **[TL-5.3-9]** When `normal_reference` is `contact_interface_local`, the producer MUST supply `n` in the field's provenance, expressed in the same frame as `force_vector`. If `n` cannot be supplied, the producer MUST either fall back to `sensor_surface_nominal` or set `normal_force` to `null`. It MUST NOT claim `contact_interface_local` without `n`.

> **[TL-5.3-10]** `measurement_axis` MAY be used as `normal_reference` only when the measurement axis is aligned with the declared contact normal within a producer-declared angular tolerance. When the axis and the contact normal differ by more than that tolerance, the reading is an axial force, not a contact normal force: it MUST be recorded in `sensor_specific`, and `normal_force` MUST be `null`.

> **[TL-5.3-11]** When a frame contains multiple contact regions whose local normals differ, and the producer cannot supply a single normal that validly represents the aggregate, `normal_force` MUST be `null`. A producer MUST NOT compress per-contact local normals into one undeclared scalar.

**三种法向的区别**：

| `normal_reference` | 含义 | 适用场景 |
|---|---|---|
| `sensor_surface_nominal` | 传感器表面的名义法向 | 平面触觉传感器 |
| `contact_interface_local` | 接触点的局部法向 | 曲面指尖、单点接触 |
| `measurement_axis` | 传感器标定的测量轴 | 单轴力传感器，且轴与法向对齐 |

**为什么 `measurement_axis` 需要限制**：单轴力传感器测的是沿敏感轴的力分量。如果敏感轴与接触界面法向有夹角，测到的是轴向分量，不是法向力。为了「让所有单轴传感器都能输出 `normal_force`」而放宽定义，会让这个字段退化成「某个方向的力」，失去可比性。

**曲面传感器不能用全局 Z 轴冒充局部法向**：弧形指尖在不同位置接触时局部法向不同；声明 `sensor_surface_nominal` 是诚实的，声明 `contact_interface_local` 却不给 `n` 是错的。

**为什么多接触点要允许 null**：两个接触区域各有法向 `n_A`、`n_B`，受不同方向的力。把力合成一个三维向量再乘一个法向，得到的是一个没有物理意义的数。宁可缺失，不要制造假精确。

**为什么必须叫 `normal_force` 而不叫 `force_magnitude`**：`magnitude` 在力学中固定指 `‖F‖`。用 `magnitude` 表示法向力会让按惯例阅读的第三方理解错，而且这个错误**数值合法、单位正确、不报错**——是最难发现的一类缺陷。

### 5.4 `force_vector`

| 项 | 内容 |
|---|---|
| 定义 | 接触物体或环境施加在传感器上的力，在声明坐标系中的三维分量 |
| 可观测量 | `tactile:ContactForce` |
| 数据类型 | 数组，恰好 3 个数值 |
| 单位 | **牛顿（`N`）** |
| 坐标 | 必须引用 `dimension = 3` 的坐标系；坐标系键名 `force_vector_frame` |
| 词表 | 无 |

> **[TL-5.4-1]** `force_vector` MUST be an array of exactly 3 finite numbers in newtons.

> **[TL-5.4-2]** `force_vector` MUST reference a frame declared with `dimension = 3` in `frames_of_reference`.

> **[TL-5.4-3]** A producer MUST NOT emit `force_vector` when the coordinate frame of the underlying measurement is unknown. Declaring a frame that is not the actual frame is a validation error.

> **[TL-5.4-4]** `force_vector` MUST express the force exerted **by the contacting object or environment on the sensor**. A producer whose native convention is the opposite (force exerted by the sensor on the object) MUST negate the vector and record the conversion in the field's provenance.

> **[TL-5.4-5]** `torque_vector` MUST follow the same action–reaction convention as `force_vector` when both are present in a frame.

**为什么必须固定正方向约定**：同一个物理作用，约定不同会输出相反数。传感器 A 报 `[0, 0, 2.5]`、传感器 B 报 `[0, 0, -2.5]`，可能测的是同一件事。不定义约定，两个正确的测量看起来互相矛盾。

**选择「物体作用于传感器」的理由**：传感器物理上承受的是这个载荷，多数力/力矩传感器的原始输出也按这个方向标定。但这只是约定，不是物理定律——所以 TL-5.4-4 允许转换，只要求记录。

**分量的顺序由坐标系定义决定，不由本规范规定。** 若规范自己规定 `[Fx, Fy, Fz]`，而某些传感器的原始轴序不同，实现者就必须在两处维护同一份知识，且无法被机器校验。正确的做法是把轴序交给坐标系声明（8.3）——把「规范说不清」变成「规范要求说清」。

### 5.5 `torque_vector`

| 项 | 内容 |
|---|---|
| 定义 | 接触力矩在声明坐标系中、相对声明参考点的三维分量 |
| 可观测量 | `tactile:ContactTorque` |
| 数据类型 | 数组，恰好 3 个数值 |
| 单位 | **牛·米（`N.m`）** |
| 坐标 | 必须引用 `dimension = 3` 的坐标系，且必须声明参考点；坐标系键名 `torque_vector_frame` |
| 词表 | 无 |

> **[TL-5.5-1]** `torque_vector` MUST be an array of exactly 3 finite numbers in newton-metres.

> **[TL-5.5-2]** `torque_vector` MUST reference a frame declared with `dimension = 3` in `frames_of_reference`.

> **[TL-5.5-3]** `torque_vector` MUST be accompanied by a declared `reference_point`. A non-null `torque_vector` without `reference_point` is a validation error.

> **[TL-5.5-4]** A producer MUST NOT emit `torque_vector` whose reference point differs from the declared one.

> **[TL-5.5-5]** `reference_point` MUST be expressed as a position in the same frame as `torque_vector`, in millimetres.

> **[TL-5.5-6]** When applying the translation term `r × F`, the producer MUST convert `r` from millimetres to metres before the cross product. Computing `r × F` with `r` in `mm` yields a result three orders of magnitude too large.

**为什么参考点必须声明**：力矩随参考点变化。力的坐标变换只旋转，力矩的变换还要加一项：

```
力：   F' = R · F
力矩： M' = R · M + r × F
```

两个传感器都输出 `[0, 0, 1.0]`，一个以传感器原点为参考、一个以接触点为参考，物理意义完全不同却看起来一样。没有参考点，这个值无法被解释，更无法与其他数据比较。

**为什么单位换算要单列一条**：位置用 `mm`、力矩用 `N.m`、力用 `N`。这是三种不同的基准单位。`r` 以毫米代入 `r × F`，结果会大 1000 倍，而且数值看起来仍然「像那么回事」。这是最容易漏、也最难事后发现的错误。

### 5.6 `slip_event`

| 项 | 内容 |
|---|---|
| 定义 | 该帧是否发生滑移 |
| 可观测量 | `tactile:SlipEvent` |
| 数据类型 | 三态布尔：`true` / `false` / `null` |
| 单位 | 无 |
| 坐标 | 不适用 |
| 词表 | 闭集 `{true, false, null}` |

> **[TL-5.6-1]** `slip_event` MUST NOT have provenance type `direct_measurement`. All slip judgments are inferences and MUST be recorded as `model_inference` with a `method_id`.

> **[TL-5.6-2]** `slip_event` MUST be `true`, `false`, or `null`.

> **[TL-5.6-3]** `slip_event` MUST be `null` if and only if the producer cannot determine slip for that frame. A producer MUST NOT emit `false` to mean "not measured".

**为什么不允许 `direct_measurement`**：滑移不是可直接观测的物理量，任何判定都基于某种信号（振动、位移、力突变）的推断。把它记成直接测量会隐藏判定方法，使结果不可复现。

### 5.7 `slip_velocity`

| 项 | 内容 |
|---|---|
| 定义 | 滑移时接触点的二维速度 |
| 可观测量 | `tactile:SlipVelocity` |
| 数据类型 | 数组，恰好 2 个数值 |
| 单位 | **毫米每秒（`mm/s`）** |
| 坐标 | 必须引用 `dimension = 2` 的切平面坐标系；坐标系键名 `slip_velocity_frame` |
| 词表 | 无 |

> **[TL-5.7-1]** `slip_velocity` MUST be an array of exactly 2 finite numbers in millimetres per second (UCUM `mm/s`).

> **[TL-5.7-2]** `slip_velocity` MUST reference a `dimension = 2` frame whose axes lie in the contact tangent plane. A frame with an out-of-plane axis is a validation error.

> **[TL-5.7-3]** `slip_velocity` MUST express the motion of the contacting object relative to the sensor surface.

> **[TL-5.7-4]** When `slip_event` is not `true`, `slip_velocity` SHOULD be `null`. A non-null value with `slip_event = false` is a warning, not an error — a sensor may report residual motion below its slip threshold.

### 5.8 `temperature`

| 项 | 内容 |
|---|---|
| 定义 | 温度测量值 |
| 可观测量 | `tactile:Temperature` |
| 数据类型 | 标量数值 |
| 单位 | **摄氏度（`Cel`）** |
| 坐标 | 不适用 |
| 词表 | 无 |

> **[TL-5.8-1]** `temperature` MUST be a finite number in degrees Celsius (UCUM `Cel`).

> **[TL-5.8-2]** `temperature` MUST NOT be non-null unless the measurement target is declared and is one of `sensor_body`, `contact_interface`, `object`.

> **[TL-5.8-3]** A producer MUST NOT report a single temperature value that aggregates multiple measurement targets. Report one target per value.

> **[TL-5.8-4]** When a producer measures temperature at more than one location on the same target, each location MUST be reported separately — as a separate instance, or as a separate structured entry in `sensor_specific` with its position declared. A single `temperature` value MUST NOT average them.

**为什么必须声明测量对象**：温度有三种可能——传感器自身、接触界面、被操作物体。三者数值差异可达数十度。只写「°C」，下游无法知道这个 36.5 是环境、是手指、还是物体。

**为什么同一目标也要区分位置**：接触中心与接触边缘都是 `object`，但温度可能不同。允许合并成一个值，等于允许生产者做一个未声明的平均。

---

## 6 非核心字段

本章字段不属于核心。其键 MAY 缺失，其语义不受本规范完全约束。

本章定义 4 个活跃非核心字段（2 个 Context Extension、2 个 Semantic Extension）与 3 个弃用字段。加上第 5 章的 8 个核心字段，本规范共定义 15 个字段键。

### 6.1 `manipulation_phase`（Context Extension）

任务阶段。开放词表（`approach` / `grasp` / `lift` / `transport` / `place` / `release` 为建议值）。

> **[TL-6.1-1]** `manipulation_phase` values MUST NOT be interpreted as cross-task semantics. The vocabulary is task-specific.

**为什么不是核心**：任务阶段依赖具体任务定义，不是跨任务的通用语义。用固定闭集只会逼生产者填一个不准确的阶段——不同任务的阶段划分本来就不同。

### 6.2 `contact_region`（Context Extension）

接触发生在末端执行器的哪个区域。闭集 7 值：`palmar` / `digital` / `lateral` / `proximal` / `distal` / `dorsal` / `other`。

> **[TL-6.2-1]** `contact_region` MUST be one of the seven listed values when present.

> **[TL-6.2-2]** A producer MUST NOT treat `contact_region` as a complete or mutually exclusive classification. Its values are drawn from different axes (surface side, finger identity, relative position) and more than one may apply to a single contact.

> **[TL-6.2-3]** `contact_region` MUST NOT be used as the sole basis for cross-device comparison of contact location.

**为什么不是核心**：三个理由，任何一个单独都不足以否决，合起来足以。

| 问题 | 具体表现 |
|---|---|
| 分类维度交叉 | `digital`（手指）、`proximal`/`distal`（相对位置）、`palmar`/`dorsal`（表面朝向）、`lateral`（侧面方向）不是同一维度。一个接触点可以同时是 `digital` + `distal` + `lateral`，但字段只允许填一个 |
| 原型是人形手 | 对夹爪、吸盘、机械臂末端、柔性皮肤，七个值中六个不可用，只剩 `other` |
| 常被当作固定标签 | 实际实现中该字段多被硬编码为单一值，而不是逐帧测量结果 |

**恢复为核心的条件**：定义一个不依赖人形手解剖结构的通用接触位置模型，且该模型能覆盖至少两类非人形末端。在此之前，`contact_region` 表达的需求（接触在哪）由 `contact_centroid` 与扩展容器承担。

### 6.3 `texture_class`（Semantic Extension）

接触表面的纹理类别。闭集 6 值：`smooth` / `rough` / `granular` / `fibrous` / `sticky` / `slippery`。

> **[TL-6.3-1]** `texture_class` MUST be one of the six listed values when present.

> **[TL-6.3-2]** `texture_class` MUST NOT be interpreted as a single ordinal scale. The six labels describe different physical attributes and are not mutually exclusive.

> **[TL-6.3-3]** `texture_class` MUST NOT be derived from a physical roughness parameter without a declared mapping.

**为什么不是核心**：六个词混了至少五个不同维度。

| 标签 | 实际描述的属性 |
|---|---|
| `smooth` / `rough` | 表面粗糙程度（这一对才是序数轴） |
| `granular` | 表面形态或颗粒结构 |
| `fibrous` | 材料或表面形态 |
| `sticky` | 黏附行为 |
| `slippery` | 摩擦或滑动行为 |

它们不互斥：一个表面可以既 `fibrous` 又 `rough`，既 `sticky` 又 `rough`。所以不能构成单选、序数的分类。

**更根本的问题**：一个从未被任何传感器或适配器实际产出过的字段，不具备「跨传感器通用」的实证基础。它在实践中几乎全部被声明为不支持或置空。

**恢复为核心的条件**：拆成独立可观测的属性并各自给出测量定义——Surface Morphology、Surface Roughness、Frictional Behavior、Adhesion Behavior。这需要新的测量方法与验证，属于未来版本议题。

### 6.4 `object_deformation`（Semantic Extension）

物体因接触产生的形变，单位 `mm`。

> **[TL-6.4-1]** `object_deformation` MUST NOT be reported unless the deformed object is identified. Deformation of the sensor's elastomer is NOT object deformation.

> **[TL-6.4-2]** A producer that measures sensor elastomer deformation MUST record it as a derived feature in `sensor_specific`, not as `object_deformation`.

**为什么不是核心**：「到底是谁发生了形变」这个问题没有答案。被操作物体、传感器弹性体、接触界面三者语义不同。视觉触觉传感器（GelSight 类）看到的是**弹性体的形变**，不是物体形变。这是语义错误，不是单位错误。

**恢复为核心的条件**（六项全部有答案）：测量对象、数学定义、参考基准、单位与方向、可实施性、应用价值。

### 6.5 弃用字段

以下字段保留键名，可读，但新数据 MUST NOT 使用。

| 字段 | 类型 | 替代 | 原因 |
|---|---|---|---|
| `force_magnitude` | 标量，`N` | `normal_force` | 名称与力学惯例冲突：magnitude 是 `‖F‖` |
| `confidence` | 标量，`1` | 无 | 「对什么置信」无定义，人工标注把握与模型概率不可比 |
| `compliance_level` | 字符串 | 由 `capabilities` + `field_status` 计算（10.2） | 等级可由能力与状态算出，存储会造成两个真相源 |

> **[TL-6.5-1]** A producer of native V3.0 data MUST NOT emit a deprecated field with a non-null value.

> **[TL-6.5-2]** A conformant validator MUST report an **error** when a native V3.0 record carries a deprecated field with a non-null value, and a **warning** when a record with a migration audit does.

**为什么分两级**：TL-6.5-1 约束的是生产者，TL-6.5-2 约束的是校验器。若校验器对所有情况都只报 warning，TL-6.5-1 就永远无法被强制执行——一份全是弃用字段的原生数据也会「通过」，只是附带几条提示。但迁移数据不同：旧格式里这些字段是合法的，迁移工具保留原值是为了可追溯（11.3 要求不推断、不丢失），此时报 error 会把每一份迁移数据都判为不合规。

所以分界线是**数据来源**，不是字段本身：原生数据出现即 error，带迁移审计的数据出现即 warning。

---

## 7 能力与可用性

### 7.1 能力声明

> **[TL-7.1-1]** A producer MUST declare, for every core field, whether it has the capability to produce a valid value.

> **[TL-7.1-2]** Capability declarations MUST be scoped to at most one channel or instance. A producer MUST NOT emit a single capability object covering channels with differing actual capabilities.

> **[TL-7.1-3]** A capability declaration of `true` asserts that the producer, under a declared configuration and processing method, can produce a value conforming to the field's semantic definition — not merely that it can compute a number.

**能力与值的区别**：能力回答「这个生产者能不能测这个量」，值回答「这一帧测到了什么」。两者独立。

**TL-7.1-3 的意义**：能算出一个形变图像的 RMS，不等于有输出毫米级物体形变的能力。把「能算出一个数」当作「有能力产出符合语义的值」，正是代理量混入核心字段的根源。

### 7.2 可用性状态

**核心状态四类（物理可用性）**：

| 状态 | 含义 | 可恢复 | 下游处理 |
|---|---|---|---|
| `not_acquired` | 有能力，但这一帧没采集到 | 是 | 跳过该帧该字段，不要当零值 |
| `invalid` | 采集了但无效（饱和、越界、校验失败） | 可能 | 跳过，并怀疑同帧其他字段 |
| `unsupported` | 该生产者没有这个能力 | 否 | 整条流排除该字段 |
| `unknown_for_migration` | 旧数据无法判断当时状态。**仅限迁移使用** | 否 | 只能当缺失，不得推断 |

**扩展状态（工作流与适用性）**：

| 状态 | 含义 | 下游处理 |
|---|---|---|
| `not_annotated` | 数据已采集，但标注尚未完成 | 跳过，不要当作「无该属性」 |
| `not_applicable` | 该帧该字段无意义（如未接触时的 `contact_centroid`） | 跳过 |

> **[TL-7.2-1]** `unknown_for_migration` MUST only be produced by a migration tool. A producer of native V3.0 data MUST NOT emit it.

> **[TL-7.2-2]** A dataset containing `unknown_for_migration` MUST declare a migration audit with the source specification version.

> **[TL-7.2-3]** A conformant validator MUST report an error if `unknown_for_migration` appears without a migration audit.

> **[TL-7.2-4]** A Core conformance validator MUST recognize `not_annotated` and `not_applicable` as valid extension states on core fields. It MUST NOT report them as an unknown enum value, and MUST NOT treat a frame carrying them as a conformance failure.

> **[TL-7.2-5]** A validator MUST reject `not_annotated` or `not_applicable` for a field whose value is non-null.

**为什么物理状态与工作流状态要分开**：`not_annotated` 回答的是「标注走到哪一步」，不是「这个物理量为什么测不到」。二者混在同一集合里，下游就无法区分「数据本身不完整」和「数据完整但标注未完成」——这两种情况的处理方式完全不同：前者要重新采集，后者只需继续标注。

**但为什么 Core 校验器必须识别它**：`contact` 允许人工标注（TL-5.1-4）。一个数据集可能已有完整触觉图像但尚未标注接触判定，此时 `capability: true` + `value: null`，`not_acquired` 与 `invalid` 都不符合实际。若校验器把 `not_annotated` 判为未知枚举，允许人工标注的核心字段就无法表达现实状态。

**分层，但不割裂**：状态分类上分开，校验行为上必须认识彼此。

### 7.3 能力、值、状态的一致性

| 能力 | 值 | 是否需要状态声明 | 判定 |
|---|---|---|---|
| `false` | `null` | **不需要**（可省略，推导为 `unsupported`） | 合规 |
| `false` | 非 `null` | — | **违规** |
| `true` | 有效值 | 不需要 | 合规 |
| `true` | `null` | **必须** | 合规，状态必须是 `not_acquired` / `invalid` / `not_annotated` |

> **[TL-7.3-1]** A field whose capability is `false` MUST be `null`.

> **[TL-7.3-2]** A field whose value is `null` and whose capability is `true` MUST have an explicit availability state.

> **[TL-7.3-3]** A field whose value is `null` and whose capability is `false` MAY omit the availability state.

> **[TL-7.3-4]** A field whose value is `null` and whose capability is `true` MUST NOT carry the state `unsupported`.

**为什么这一节是整套约束的核心**：能力声明与字段取值之间如果没有交叉校验，就会出现「声明有能力、填的是代理量」而无人发现的情况。能力、值、状态三者构成一个闭合的三角，任意两角确定后第三角必须自洽。

---

## 8 坐标系

### 8.1 声明要求

> **[TL-8.1-1]** Every vector-valued field MUST reference a frame declared in the dataset's `frames_of_reference`.

> **[TL-8.1-2]** A frame declaration MUST answer all of: `frame_id`, `dimension`, `frame_type`, `handedness`, axis directions, `reference_object`.

> **[TL-8.1-3]** `dimension` MUST be `2` or `3`. A frame with `dimension = 2` MUST declare exactly the axes `x` and `y`. A frame with `dimension = 3` MUST declare exactly the axes `x`, `y`, and `z`.

> **[TL-8.1-4]** A frame declaration MAY additionally provide a transform reference to another frame.

**为什么必须显式声明维度**：`contact_centroid` 是二维量、`force_vector` 是三维量。如果坐标系没有维度属性，「二维坐标引用了一个三维系」这种错误无法被机器检出。

**`frames_of_reference` 的元素结构**：

| 键 | 必填 | 类型 | 含义 |
|---|---|---|---|
| `frame_id` | 是 | string | 坐标系标识，数据集内唯一；字段通过它引用 |
| `dimension` | 是 | integer | `2` 或 `3` |
| `frame_type` | 是 | string | `sensor_local` / `robot_link` / `robot_base` / `world` |
| `handedness` | 是 | string | 当前仅允许 `right` |
| `axes` | 是 | object | 每个轴的含义，如 `{"x": "tangential_1", "y": "tangential_2"}` |
| `reference_object` | 是 | string | 该坐标系相对什么物体定义，如 `sensor_sensitive_surface` |
| `transform_ref` | 否 | string | 指向 `transforms` 中某条变换的 `transform_id` |

### 8.2 坐标系类型

> **[TL-8.2-1]** `frame_type` MUST be one of `sensor_local`, `robot_link`, `robot_base`, or `world`.

> **[TL-8.2-2]** `handedness` MUST be `right`.

> **[TL-8.2-3]** For a frame with `dimension = 2`, `handedness = right` MUST be interpreted as: rotation from the `x` axis toward the `y` axis is counter-clockwise when viewed from the positive side of the surface normal. This is a two-dimensional orientation convention, not an application of the three-dimensional right-hand rule.

**本规范不规定必须使用哪种类型。** TLabel 数据不一定来自机器人：独立台架、单独采集的传感器视频、尚未安装的新型传感器，这些都没有 `base_link`。强迫统一坐标系只会逼生产者填造出来的变换矩阵。

**为什么不强制使用 REP-103**：REP-103 假设存在 `base_link`，且假设数据来自机器人。这两个前提对独立采集的触觉数据不成立。本规范采用「不规定用哪个系，但规定任何被表达的向量都必须能被第三方准确解释」的方案。

### 8.3 轴语义

> **[TL-8.3-1]** A frame declaration MUST specify the meaning of each axis it defines.

> **[TL-8.3-2]** A frame with `frame_type = sensor_local` MAY declare one axis as `nominal_surface_normal`. This declaration MUST NOT be interpreted as the contact normal at every contact point.

> **[TL-8.3-3]** A producer MUST NOT assume that the z axis of a sensor-local frame is the contact normal for curved or multi-point contact.

**为什么不能把「Z 轴 = 法向」写成规范**：

| 场景 | 坐标系 Z 轴 | 接触法向 |
|---|---|---|
| 平面触觉传感器 | 垂直表面 | 恰好一致 |
| 弧形指尖 | 固定方向 | **随接触位置变** |
| 多 taxel | 固定方向 | **各点不同，汇总后无法用单一法向解释** |

这条规则只在第一种场景成立。把偶然相同的关系变成所有传感器必须遵守的标准，会制造新的漏洞。

### 8.4 变换

> **[TL-8.4-1]** Transform relationships between frames MAY be recorded or referenced. TLabel does NOT implement the transform engine.

> **[TL-8.4-2]** Cross-sensor comparison of vector components REQUIRES a verifiable transform. Without one, a consumer MUST NOT compare raw components.

> **[TL-8.4-3]** A torque value MUST NOT be transformed using only a rotation matrix. The translation term `r × F` MUST be applied.

> **[TL-8.4-4]** A recorded transform MUST declare: the source frame, the target frame, the rotation representation and its element ordering, the translation vector and the frame it is expressed in, the unit of the translation, and whether the transform was calibrated or estimated.

> **[TL-8.4-5]** A transform without a declared direction MUST be treated as unusable. A consumer MUST NOT guess whether it maps A→B or B→A.

**`transforms` 的元素结构**：`transforms` 是数据集级的可选数组，与 `frames_of_reference` 并列。TL-8.4-4 要求的六项信息在这里逐键落地——若不定这个结构，「变换必须声明方向」就无法被机器检查。

| 键 | 必填 | 类型 | 含义 |
|---|---|---|---|
| `transform_id` | 是 | string | 变换标识，数据集内唯一 |
| `source_frame` | 是 | string | 源坐标系 `frame_id` |
| `target_frame` | 是 | string | 目标坐标系 `frame_id` |
| `rotation_representation` | 是 | string | `quaternion` / `matrix_3x3` / `euler_zyx` |
| `rotation_element_order` | 是 | string | 元素顺序，如 `wxyz` / `row_major` / `intrinsic` |
| `translation` | 是 | array | 平移向量，长度与坐标系维度一致 |
| `translation_frame` | 是 | string | 平移向量所在坐标系 |
| `translation_unit` | 是 | string | 附录 A 的长度码 |
| `calibration` | 是 | string | `calibrated` / `estimated` |

`rotation_element_order` 单列一个键，是因为同一个 `matrix_3x3` 按行读和按列读互为转置——不声明顺序，接收方只能猜。这是四元数 `wxyz` 与 `xyzw` 之争的同一类问题。

**记录变换所需的信息，和负责执行变换，是两个完全不同的责任。** 前者是数据格式的一部分，后者是工具链（如 ROS TF）的工作。

**为什么方向必须声明**：`p_B = R_BA · p_A + t_BA` 与 `p_A = R_AB · p_B + t_AB` 互为逆变换。只写「变换矩阵」，不同实现者会取不同方向，结果差一个旋转。

---

## 9 来源与上下文

### 9.1 来源的分层继承

来源信息按生命周期分层。**下层继承上层，只在发生变化或需要覆盖时才在更细的层记录。** 逐帧重复相同信息既浪费体积，又制造不一致。

| 层 | 记录什么 | 声明位置 | 变化频率 |
|---|---|---|---|
| 设备级 | 型号、固件、序列号、标定日期与标定方法 | 数据集级 `provenance` | 几乎不变 |
| 会话级 | 本次采集用的标定文件、环境条件、采集配置 | 数据集级或经 `session_id` 关联 | 每次采集 |
| 生产者级 | 适配器 / 导出器 / 标注工具的标识与版本 | 数据集级 `provenance` | 每次软件升级 |
| 字段级 | 该字段的值由什么方法产生（`method_id`、模型版本、法向、权重来源） | 帧级 `field_provenance` | 每字段，可能每帧变 |
| 帧级 | 本帧相对字段级声明的覆盖或变更 | 帧级 `field_provenance` 的覆盖条目 | 少数帧 |

> **[TL-9.1-1]** Device-level provenance MUST be declared once at dataset level. It MUST NOT be repeated per frame.

> **[TL-9.1-2]** Producer-level provenance — the identity and version of the adapter, exporter, or annotation tool that produced the record — MUST be declared at dataset level, and MUST change when the producing software version changes.

> **[TL-9.1-3]** Session-level provenance (calibration file, environmental conditions, acquisition configuration) MUST be declared once per session, not per frame.

> **[TL-9.1-4]** A frame-level provenance entry MUST be recorded only when it overrides or adds to the field-level declaration. A frame that repeats an unchanged field-level declaration is not a validation error, but it is redundancy that a producer SHOULD avoid.

> **[TL-9.1-5]** When a value's production method changes mid-stream, the producer MUST record the change at frame level rather than silently continuing under the old declaration.

**为什么必须分层**：一个百万帧的数据集，如果每帧都重复写「标定文件 v3.2」「适配器 0.25.3」，体积会膨胀数十倍，且任何一次版本升级都要重写全量帧——这必然导致部分帧漏改，出现同一数据集内版本不一致。分层继承把「不变的东西」固定在数据集级，「会变的东西」下沉到字段级和帧级。

**记录同步所需的信息，和负责同步，是两个不同的责任。** 本节只规定前者。

### 9.2 值级来源

> **[TL-9.2-1]** Every non-null core field value MUST have a declared provenance type.

> **[TL-9.2-2]** Value-level provenance MUST be recorded separately from device-level provenance. A device-level record MUST NOT be used to infer how a specific value was produced.

> **[TL-9.2-3]** When a value carries no field-level provenance entry, its provenance MUST be resolvable from a coarser declared layer (producer-level, session-level, or device-level). A value whose provenance cannot be resolved from any declared layer is a validation error.

### 9.3 来源类型

五类，无第六类：

| 类型 | 含义 | 必需信息 |
|---|---|---|
| `direct_measurement` | 该值由传感器作为其测量通道的直接输出提供 | 传感器或通道标识；适用时引用标定记录 |
| `derived_measurement` | 由其他物理量经确定性计算得到 | 输入字段或数据来源；`method_id` 及版本 |
| `model_inference` | 由模型推断 | `method_id`；模型版本或稳定引用 |
| `human_annotation` | 人工标注 | `annotator_id`；适用时标注规范版本 |
| `externally_supplied` | 由外部数据源提供 | 外部来源标识；版本或可追溯引用 |

> **[TL-9.3-1]** There is no "proxy" provenance type. A value that is neither a measurement, a derivation, an inference, an annotation, nor an external supply MUST NOT be placed in a core field.

> **[TL-9.3-2]** Each provenance type MUST carry the required information listed in the table above. A missing required item is a validation error.

> **[TL-9.3-3]** `direct_measurement` means the value is provided by the sensor as the direct result of its measurement channel — not that no computation occurred. Vendor calibration curves and internal signal processing are part of the measurement channel and do not make a value derived.

> **[TL-9.3-4]** `derived_measurement` MUST declare a `method_id`. A derived value whose computation is not identified cannot be reproduced or compared.

**为什么 `direct_measurement` 要这样定义**：几乎所有真实传感器都需要厂商校准曲线和信号处理才能输出带物理单位的读数。如果把「经过计算」等同于「派生」，那么所有传感器读数都是派生量，`direct` 这个类别就没有意义了。

正确的界线是：**传感器作为测量通道给出的，是直接测量；适配器在更高层对已有数据二次推算的，是派生。**

### 9.4 测量上下文

> **[TL-9.4-1]** The following context MUST be present whenever the corresponding field is non-null:

| 字段 | 必填上下文 |
|---|---|
| `contact_centroid` | `centroid_method`；`pressure_weighted` 时还需权重来源 |
| `normal_force` | `normal_reference`；`contact_interface_local` 时还需 `normal_vector`；`measurement_axis` 时还需对齐容差 |
| `force_vector` | 坐标系；若做过方向约定转换，需记录 |
| `torque_vector` | `reference_point` |
| `temperature` | `measurement_target` |
| `slip_event` | `method_id` |

> **[TL-9.4-2]** A validator MUST reject a non-null core value that lacks a required context item listed above.

### 9.5 派生特征

> **[TL-9.5-1]** A derived feature that does not correspond to a core field MUST be recorded in `sensor_specific`.

> **[TL-9.5-2]** A structured entry in `sensor_specific` MUST include `value`, `unit`, `definition`, `method_id`, and `namespace`.

> **[TL-9.5-3]** An entry in `sensor_specific` MAY be unstructured for compatibility. Conformance level Extended requires all entries to be structured.

> **[TL-9.5-4]** `raw_sensor_values` MUST contain raw readings only (images, pressure matrices, voltages). Derived quantities MUST NOT be placed there.

> **[TL-9.5-5]** `sensor_specific` MUST NOT be used as a substitute for a core field. A value that could be expressed as a core field with valid semantics MUST NOT be placed here.

> **[TL-9.5-6]** A value whose physical meaning is unknown MUST be recorded in `sensor_specific` with `unit: "1"` and a `definition` stating that the quantity is undefined. A producer MUST NOT assign a physical unit to a value whose meaning is not established.

**三个容器的边界**：

| 容器 | 放什么 | 例子 |
|---|---|---|
| 核心字段 | 标准化的物理量 | `normal_force: 3.2` |
| `sensor_specific` | 派生但非标准的特征 | `deformation_image_rms: 0.37`（无量纲） |
| `raw_sensor_values` | 原始读数 | 原始图像、压力矩阵 |

**结构化条目的完整形态**（结构示意，尖括号为占位符，非可解析 JSON）：

```text
{
  "sensor_specific": {
    "<key>": {
      "value": <number | array | object>,
      "unit": "<附录 A 的单位码，或 \"1\">",
      "definition": "<该量的定义，一句话>",
      "method_id": "<可追溯的方法标识>",
      "namespace": "<键名所属命名空间>"
    }
  }
}
```

### 9.6 多实例

> **[TL-9.6-1]** A dataset with multiple sensor instances MUST declare them in `instances`, and every frame MUST carry `instance_id`.

> **[TL-9.6-2]** A single-sensor dataset MAY omit `instances`. All instance-scoped fields MAY then be omitted.

> **[TL-9.6-3]** `capabilities` and device-level `provenance` MUST be scoped to exactly one instance.

> **[TL-9.6-4]** `session_id` and `time_base` are dataset-scoped. An instance MAY override `time_base` when its clock is genuinely independent; the override MUST be declared in the instance.

**`instances` 的元素结构**：`instances` 是数据集级数组，与 `frames_of_reference` 并列。

| 键 | 必填 | 类型 | 含义 |
|---|---|---|---|
| `instance_id` | 是 | string | 实例标识，数据集内唯一；帧的 `instance_id` 引用它 |
| `sensor_id` | 否 | string | 该实例对应的物理传感器标识。省略时按设备级 `provenance` 只描述一台设备理解 |
| `time_base` | 否 | string | 该实例的时钟原点（TL-9.6-4）。省略时继承数据集级 |
| `capabilities` | 否 | object | 该实例的能力声明。省略时继承数据集级 |

**为什么 `instances` 必须有结构**：TL-9.6-1 要求「在 `instances` 中声明」，但不说「声明」长什么样，实现者只能自己发明。两个实现各发明一套，`instance_id` 对不上时谁都没错，但数据读不出来。

**`time_base` 覆盖的判据**：一个实例的帧可以用数据集级的 `time_base`，也可以用该实例自己声明的那个；用第三个值即为错误。这条让「双传感器、各自独立时钟」成为可表达的场景，同时不给「随手写个别的原点」留后门。

### 9.7 时间

> **[TL-9.7-1]** `timestamp_s` MUST be a finite number in seconds (UCUM `s`).

> **[TL-9.7-2]** The origin of `timestamp_s` MUST be declared by the dataset-level `time_base`, one of `dataset_start`, `session_start`, `unix_epoch`, or `device_clock`.

> **[TL-9.7-3]** `timestamp_s` MUST be monotonically non-decreasing within an instance. Equal consecutive values are allowed; decreasing values are a validation error.

> **[TL-9.7-4]** A producer MUST NOT change `time_base` between frames of the same instance.

> **[TL-9.7-5]** When `time_base` is `device_clock`, the clock identity MUST be declared in the device-level provenance.

**为什么必须固定时间语义**：若同一个字段名在不同数据里同时表示「帧序号 / 帧率」、「原始设备时间戳」、「毫秒数除以 1000」，三者都叫 `timestamp_s` 但原点不同、单位来源不同。下游拿两个数据集的 `timestamp_s` 做对齐，会得到静默错误的结果。

时钟同步、漂移补偿不属于 TLabel。但时间戳表达什么，必须属于。

---

## 10 编码与符合性

### 10.1 序列化

> **[TL-10.1-1]** JSON is the normative reference encoding of this specification.

> **[TL-10.1-2]** Alternative container formats MAY represent TLabel records, provided that their serialization preserves all normative semantic and structural constraints defined here. Semantic equivalence, not file format, is what conformance requires.

> **[TL-10.1-3]** Field names MUST use `snake_case` exactly as defined in this specification. Case variants are validation errors.

**为什么不能只允许 JSON**：规范要定义的是「数据的语义如何表达」，不是「数据集必须存成什么文件」。只要容器保留了字段、类型、缺失状态、来源和上下文，就应当被接受。

**记录的三层结构**：

| 层 | 内容 |
|---|---|
| 数据集级 | `session_id`、`time_base`、`frames_of_reference`、`transforms`、`instances`、device-level `provenance` |
| 实例级（多传感器时） | `instance_id`、`capabilities`、可选 `time_base` 覆盖 |
| 帧级 | `timestamp_s`、8 个核心字段键、可选非核心字段、`field_status`、`field_provenance`、`sensor_specific`、`raw_sensor_values` |

**数据集级键**：

| 键 | 必填 | 类型 | 含义 | 依据 |
|---|---|---|---|---|
| `session_id` | 是 | string | 本次采集会话标识 | 9.6 |
| `time_base` | 是 | string | `timestamp_s` 的原点 | TL-9.7-2 |
| `frames_of_reference` | 是 | array | 坐标系声明；无向量字段时可为空数组 | TL-8.1-1 |
| `capabilities` | 是（单传感器） | object | 8 个核心字段的能力布尔值 | TL-7.1-1 |
| `provenance` | 是 | object | 设备级 + 生产者级来源 | TL-9.1-1、TL-9.1-2 |
| `frames` | 是 | array | 帧数组 | — |
| `transforms` | 否 | array | 坐标系变换声明 | TL-8.4-4 |
| `instances` | 多传感器必填 | array | 实例声明 | TL-9.6-1 |
| `migration` | 迁移数据必填 | object | 迁移审计，含源规范版本 | TL-7.2-2 |
| `spec_version` | 否 | string | 生产者记录的本规范版本，用于下游路由；格式本规范不规定 | — |

**帧级键**：

| 键 | 必填 | 类型 | 含义 |
|---|---|---|---|
| `timestamp_s` | 是 | number | 采样时刻，单位 `s` |
| 8 个核心字段键 | 是（键必须存在，值可为 `null`） | 见 5 章 | 核心语义字段 |
| `field_status` | 条件 | object | 字段 → 可用性状态；仅在值为 `null` 且能力为 `true` 时必需 |
| `field_provenance` | 条件 | object | 字段 → 来源条目；非 null 核心字段必需 |
| `contact_centroid_frame` | 条件 | string | `contact_centroid` 非 null 时必需 |
| `force_vector_frame` | 条件 | string | `force_vector` 非 null 时必需 |
| `torque_vector_frame` | 条件 | string | `torque_vector` 非 null 时必需 |
| `slip_velocity_frame` | 条件 | string | `slip_velocity` 非 null 时必需 |
| `instance_id` | 多传感器必填 | string | 本帧所属实例 |
| `sensor_specific` | 否 | object | 派生特征容器 |
| `raw_sensor_values` | 否 | object | 原始读数容器 |
| 4 个非核心字段键 | 否 | 见 6 章 | 上下文与语义扩展 |
| 3 个弃用字段键 | 否 | 见 6.5 | 原生数据必须为 `null` 或省略 |

**完整骨架**（结构示意，非合规示例。`a | b` 表示候选值，`<...>` 表示占位符；本块可被 JSON 解析器读取，但取值不是真实数据）：

```json
{
  "session_id": "<string>",
  "time_base": "dataset_start | session_start | unix_epoch | device_clock",
  "frames_of_reference": [
    {
      "frame_id": "<string>",
      "dimension": 2,
      "frame_type": "sensor_local | robot_link | robot_base | world",
      "handedness": "right",
      "axes": {"x": "<axis meaning>", "y": "<axis meaning>"},
      "reference_object": "<string>",
      "transform_ref": "<transform_id, optional>"
    }
  ],
  "transforms": [
    {
      "transform_id": "<string>",
      "source_frame": "<frame_id>",
      "target_frame": "<frame_id>",
      "rotation_representation": "quaternion | matrix_3x3 | euler_zyx",
      "rotation_element_order": "<string>",
      "translation": [0.0, 0.0, 0.0],
      "translation_frame": "<frame_id>",
      "translation_unit": "mm",
      "calibration": "calibrated | estimated"
    }
  ],
  "capabilities": {
    "contact": true,
    "contact_centroid": true,
    "normal_force": false,
    "force_vector": false,
    "torque_vector": false,
    "slip_event": false,
    "slip_velocity": false,
    "temperature": false
  },
  "provenance": {
    "device": {"<device-level keys>": "<value>"},
    "producer": {"<producer-level keys>": "<value>"}
  },
  "instances": [
    {
      "instance_id": "<string>",
      "sensor_id": "<string, optional>",
      "time_base": "<override, optional>",
      "capabilities": {"<field>": true}
    }
  ],
  "frames": [
    {
      "timestamp_s": 0.0,
      "contact": null,
      "contact_centroid": null,
      "normal_force": null,
      "force_vector": null,
      "torque_vector": null,
      "slip_event": null,
      "slip_velocity": null,
      "temperature": null,
      "field_status": {"<field>": "<state>"},
      "field_provenance": {"<field>": {"type": "<provenance type>"}},
      "sensor_specific": {},
      "raw_sensor_values": {}
    }
  ],
  "migration": {"source_spec_version": "<string>"}
}
```

**`field_status` 与 `field_provenance` 的结构**：两者都是「字段名 → 值」的对象，键为 8 个核心字段名，值分别为可用性状态字符串与来源对象。

### 10.2 符合性等级

| 等级 | 名称 | 查什么 | 能否声明「符合 TLabel V3.0」 |
|---|---|---|---|
| Structural | 结构验证 | 键存在、数据类型、单位代码 | **否** |
| Core | 核心符合 | 结构验证 + 能力/状态/值一致 + 非 null 值有来源 + 坐标系可解析 | **是** |
| Extended | 扩展符合 | 核心符合 + `sensor_specific` 全结构化 + `method_id` 可追溯 + 多实例关联完整 | **是** |

> **[TL-10.2-1]** A validator MUST report which conformance level was achieved.

> **[TL-10.2-2]** Only Core or Extended conformance MAY be reported as "TLabel V3.0 Conformant". Structural validation alone MUST NOT be presented as conformance.

> **[TL-10.2-3]** A report of Structural validation MUST state which semantic checks were not performed.

> **[TL-10.2-4]** A conformance level MUST be computed from the record's own `capabilities` and `field_status`, not read from a stored field.

**为什么 Structural 不能叫「Minimal 符合」**：本规范有多条全局 MUST——每个非空字段必须有来源、能力与值必须一致、向量必须引用坐标系。一个只查键和类型的验证器完全不检查这些，却报告「TLabel Conformant: Minimal」，会让使用者以为数据已经符合标准。

**Structural 是验证范围，不是符合等级。** 这个区分必须写进名称里，否则一定被误读。

**`compliance_level` 为什么不是字段**：它是 `capabilities` 与 `field_status` 的函数。存成字段会产生两个真相源，一旦二者不一致，下游无法判断该信哪个。

### 10.3 校验层次

| 层 | 查什么 |
|---|---|
| L-A 语法 | 类型、长度、枚举、数值范围 |
| L-B 语义 | 跨字段一致性（能力/状态/来源/上下文） |
| L-C 坐标 | 坐标系可解析、维度匹配、轴含义与字段语义一致 |
| L-D 扩展 | `sensor_specific` 结构、`method_id` 可追溯 |

> **[TL-10.3-1]** A conformant validator MUST implement coordinate semantic checks. Validating numeric type and unit alone is insufficient.

**坐标语义检查项**：

| 编号 | 检查 | 违反后果 |
|---|---|---|
| C-1 | 向量字段引用的 frame 存在于 `frames_of_reference` | error |
| C-2 | `frame_type` 是四个允许值之一 | error |
| C-3 | `handedness` 是 `right` | error |
| C-4 | 轴声明与 `dimension` 一致（2 → x/y，3 → x/y/z） | error |
| C-5 | `contact_centroid` 与 `slip_velocity` 的 frame 是 `dimension = 2` | error |
| C-6 | `force_vector` 与 `torque_vector` 的 frame 是 `dimension = 3` | error |
| C-7 | `slip_velocity` 的 frame 轴位于接触切平面 | error |
| C-8 | `torque_vector` 的 `reference_point` 可解析且与力矩同系 | error |
| C-9 | `normal_force` 声明 `contact_interface_local` 时必须提供 `n` | error |
| C-10 | `n` 的模长在 `1 ± 1e-3` 内 | error |
| C-11 | 声明 `sensor_surface_nominal` 时 z 轴应为 `nominal_surface_normal` | warning |
| C-12 | 变换引用的方向与单位已声明 | error |

**为什么需要 L-C**：数值和单位都正确，但坐标系或轴含义不符合声明——这类错误用 JSON Schema 查不出来。例如把世界系的 `force_vector` 标成 `sensor_local`，数值合法、单位正确，但物理意义完全不同。

**各等级跳过什么**：

| 等级 | 执行 | 跳过 |
|---|---|---|
| Structural | L-A | L-B 全部、L-C 全部、L-D 全部、`sensor_specific` 结构检查 |
| Core | L-A、L-B、L-C | 仅 `sensor_specific` 条目的五键结构化（TL-9.5-3） |
| Extended | L-A、L-B、L-C、L-D | 无 |

### 10.4 错误报告

> **[TL-10.4-1]** Every validation error MUST cite the clause it violates.

> **[TL-10.4-2]** A report MUST distinguish three outcomes:

| 结果 | 含义 | 例子 |
|---|---|---|
| `error` | 明确违反 MUST | `normal_force` 等于 `‖F‖` |
| `warning` | 未违反 MUST，但存在风险或偏离 SHOULD | 弃用字段带非 null 值 |
| `not_verified` | 当前验证器无法验证该要求 | 变换引用存在，但引用资源不可访问 |

> **[TL-10.4-3]** A validator MUST NOT report `not_verified` as either `error` or pass. Insufficient evidence is a third outcome, not a judgment.

**为什么需要 `not_verified`**：某个坐标变换引用存在，但验证器无法访问被引用的资源。这既不该报成「数据有错」，也不该报成「已通过验证」。它属于证据不足。把三态压成两态，验证结果就不可信了。

### 10.5 错误码

> **[TL-10.5-1]** A validator MUST report errors using the codes defined in this section. A validator MAY add codes prefixed with `X_` for requirements outside this specification; it MUST NOT redefine the meaning of a code defined here.

> **[TL-10.5-2]** A validation report MUST carry, for each finding: the code, the clause, the field path, and the offending value.

**为什么错误码要进规范正文**：只要求「报出违反的条款」不足以自动化。两个验证器对同一条款可以给出一百种措辞，下游无法写断言、无法统计、无法跨版本比较。错误码把「违反了什么」变成一个可枚举的封闭集合。

**码表**（前缀表示校验层，与 10.3 对应；共 38 个码）：

| Code | 层 | 含义 | 默认条款 |
|---|---|---|---|
| `TYPE_MISMATCH` | A | 数据类型与定义不符 | 见下方说明 |
| `LENGTH_MISMATCH` | A | 数组长度不符（如二维量给了 3 个分量） | 见下方说明 |
| `ENUM_INVALID` | A | 值不在闭集内 | 见下方说明 |
| `RANGE_INVALID` | A | 超出允许范围（如 `normal_force < 0`） | TL-5.3-1 |
| `NON_FINITE_VALUE` | A | 值为 NaN 或 Inf | TL-4.3-1 |
| `KEY_MISSING` | A | 核心字段的键不存在 | TL-4.4-1 |
| `UNIT_UNKNOWN` | A | 单位代码不在附录 A 的允许集内 | TL-4.2-1 |
| `FIELD_NAME_CASE` | A | 字段名不是规范定义的形式（如 `Force_Vector`） | TL-10.1-3 |
| `NORMAL_FORCE_MISMATCH` | B | 声明了 `n`，但 `normal_force` 与 `\|F·n\|` 不符 | TL-5.3-3 |
| `VALUE_WITHOUT_CAPABILITY` | B | 能力声明为 `false`，但字段有非 null 值 | TL-7.3-1 |
| `NULL_WITHOUT_STATUS` | B | 能力为 `true`、值为 `null`，但无 `field_status` | TL-7.3-2 |
| `STATUS_WITHOUT_NULL` | B | 值非 null，却声明了 `not_acquired` / `invalid` / `not_annotated` | TL-7.2-5 |
| `STATUS_CAPABILITY_CONFLICT` | B | 显式状态与能力声明矛盾（有能力却说未采集） | TL-4.5-3 |
| `UNSUPPORTED_WITH_CAPABILITY` | B | 能力为 `true` 却声明 `unsupported` | TL-7.3-4 |
| `DATASET_UNIT_OVERRIDE` | B | 数据集级元数据试图改变字段单位 | TL-4.2-2 |
| `SLIP_VELOCITY_WITHOUT_SLIP` | B | `slip_event` 不是 `true` 却给了 `slip_velocity`（警告） | TL-5.7-4 |
| `CENTROID_CONTACT_INCONSISTENT` | B | `contact` 与 `contact_centroid` 的有无不一致（警告） | TL-5.2-4 |
| `VALUE_WITHOUT_PROVENANCE` | B | 非 null 值没有对应的 `field_provenance` 条目，且无法从更粗层解析出该值的来源 | TL-9.2-1、TL-9.2-3 |
| `PROVENANCE_INCOMPLETE` | B | 来源类型缺少该类必需的记录项 | TL-9.3-2 |
| `PROVENANCE_TYPE_FORBIDDEN` | B | 该字段不允许此类来源 | TL-9.3-1 |
| `REQUIRED_CONTEXT_MISSING` | B | 缺少字段定义要求的上下文 | 见下方说明 |
| `DEPRECATED_FIELD_POPULATED` | B | 弃用字段带非 null 值 | TL-6.5-1 |
| `MIGRATION_INFERRED` | B | 迁移结果中出现了源数据无法确定的推断值 | TL-11.3-1 |
| `MIGRATION_STATE_IN_NATIVE` | B | 原生 V3.0 数据中出现 `unknown_for_migration` | TL-7.2-3 |
| `MIGRATION_AUDIT_MISSING` | B | 出现迁移态，但迁移审计缺少源规范版本 | TL-7.2-2 |
| `INSTANCE_NOT_DECLARED` | B | 帧的 `instance_id` 未在 `instances` 中声明，或单传感器数据集出现了 `instance_id` | TL-9.6-1 |
| `TIME_BASE_INCONSISTENT` | B | 同一实例的帧之间 `time_base` 发生变化，或实例用了未声明的第三个基准 | TL-9.7-4 / TL-9.6-4 |
| `FRAME_NOT_DECLARED` | C | 向量引用的坐标系未在 `frames_of_reference` 中声明 | TL-8.1-1 |
| `FRAME_DIMENSION_MISMATCH` | C | 字段要求的维度与坐标系声明的维度不符 | 见下方说明 |
| `FRAME_AXES_MISMATCH` | C | 轴声明与 `dimension` 不一致，或轴未说明含义 | TL-8.1-3 |
| `FRAME_OUT_OF_PLANE` | C | 切平面二维字段使用了出平面的轴 | TL-5.7-2 |
| `NORMAL_VECTOR_MISSING` | C | 声明 `contact_interface_local` 但未提供 `n` | TL-5.3-9 |
| `NORMAL_VECTOR_NOT_UNIT` | C | `n` 的模长不在 `1 ± 1e-3` 内 | TL-5.3-4 |
| `NORMAL_VECTOR_FRAME_MISMATCH` | C | `n` 与 `force_vector` 不在同一坐标系 | TL-5.3-3 |
| `TORQUE_REFERENCE_MISSING` | C | `torque_vector` 非 null 但无 `reference_point` | TL-5.5-3 |
| `TORQUE_UNIT_SCALE` | C | 平移项计算未把 `r` 由 mm 换算为 m | TL-5.5-6 |
| `SENSOR_SPECIFIC_UNSTRUCTURED` | D | Extended 等级下 `sensor_specific` 条目缺必填键 | TL-9.5-2 |
| `METHOD_ID_MISSING` | D | 派生或推断值缺少 `method_id` | TL-9.3-2 |

**「默认条款」是什么意思**：表中其余各码的条款列给出该码的默认引用；五个码（`TYPE_MISMATCH` / `LENGTH_MISMATCH` / `ENUM_INVALID` / `REQUIRED_CONTEXT_MISSING` / `FRAME_DIMENSION_MISMATCH`）标「见下方说明」，因为它们服务于多个字段，而每个字段的类型、长度、词表约束写在各自的条款里。

一个码必然覆盖多个字段，所以「码 ↔ 条款」不可能一一对应。`LENGTH_MISMATCH` 报在 `force_vector` 上时，违反的是 TL-5.4-1 的「exactly 3」，不是 TL-5.2-1 的「exactly 2」。TL-10.4-1 要求引用**它违反的**条款，因此这些码的条款由字段决定：

| 码 | 用于字段 | 应引用 |
|---|---|---|
| `TYPE_MISMATCH` / `LENGTH_MISMATCH` | `contact` / `contact_centroid` / `normal_force` / `force_vector` / `torque_vector` / `slip_event` / `slip_velocity` / `temperature` | TL-5.1-1 / TL-5.2-1 / TL-5.3-1 / TL-5.4-1 / TL-5.5-1 / TL-5.6-2 / TL-5.7-1 / TL-5.8-1（依次对应） |
| `ENUM_INVALID` | `contact_region` / `texture_class` / `frame_type` / `handedness` | TL-6.2-1 / TL-6.3-1 / TL-8.2-1 / TL-8.2-2 |
| `FRAME_DIMENSION_MISMATCH` | `contact_centroid` / `force_vector` / `torque_vector` / `slip_velocity` | TL-5.2-3 / TL-5.4-2 / TL-5.5-2 / TL-5.7-2 |
| `REQUIRED_CONTEXT_MISSING` | `contact_centroid` / `normal_force` / `temperature` / `torque_vector` | TL-5.2-5 / TL-5.3-8 / TL-5.8-2 / TL-5.5-3（依次对应） |

**为什么不在码表里直接写这些条款**：那样码表会变成「字段 × 码」的笛卡尔积，而字段的类型约束已经写在 5.x 各节，重复一遍就有两个真相源。码表定义**码**的语义与分层，字段条款定义**约束**，校验器把两者接起来。

**`FRAME_DIMENSION_MISMATCH` 的歧义处理**：TL-8.1-3 约束的是**坐标系自身**的维度声明（`dimension` 只能是 2 或 3，且轴集合要与之一致），而「二维质心引用了三维系」违反的是**字段**对维度的要求（TL-5.2-3）。两者都表现为维度不符，但按 8.1-3 去回溯的人会看到一条关于坐标系声明的条款，找不到字段侧的要求。故该码的条款由字段决定。

**`NORMAL_FORCE_MISMATCH` 的判定边界**：只有当生产者同时提供了 `force_vector` 与 `n` 时才能复算。二者缺一时，本条降级为 `not_verified`——不是 `error`，也不是 pass。这是 `not_verified` 存在的实际用途之一。

### 10.6 其他序列化

JSON 是规范参考编码（TL-10.1-1），但数据集的落地格式常由下游工具链决定。

> **[TL-10.6-1]** A flattened tabular encoding (for example CSV) MUST preserve the distinction between a null value and a zero value. A null MUST be encoded as an empty cell; it MUST NOT be encoded as `0`, `0.0`, `false`, or an empty string.

> **[TL-10.6-2]** A flattened encoding MUST declare its column-to-field mapping, including the array index for vector-valued fields (for example `contact_centroid_x`, `contact_centroid_y`, `force_vector_x`).

> **[TL-10.6-3]** A columnar or array-based encoding (for example Parquet, HDF5, Zarr) MUST represent a null as an explicit null or a declared sentinel, and MUST declare which sentinel it uses. A sentinel MUST NOT be a value that is also a legal measurement.

**为什么这一条必须写成规范性条款**：一个把 `None` 一律写成 `0.0` 的导出器，会让「从未测过温度的传感器」在 CSV 里看起来「测到了 0 度」。这不是格式问题，是把「未观测」伪造成「观测为零」，且下游无法察觉。

**常见落地格式的处理方式**（informative）：

| 格式 | 处理 |
|---|---|
| CSV | 空单元格表示 null；数组字段拆成多列，列名带轴后缀 |
| HDF5 | 使用原生 null（不可用时以属性声明 `_FillValue`，且该值必须不在合法量程内） |
| Parquet | 使用 nullable column |
| FTP-1 / MTTS Zarr | 按该格式的缺失约定，但必须在数据集元数据中声明 |

**下游集成**（informative）：TLabel 记录可增强 LeRobot episode、Open X-Embodiment 元数据、RoboMimic HDF5 demonstration。增强时，被增强格式自身的缺失约定优先——但不得因此把 TLabel 的 `null` 转成该格式的合法数值。

---

## 11 版本与迁移

### 11.1 版本号

三条版本线独立：

| 版本 | 递增依据 |
|---|---|
| **Spec** | 语义化。改字段语义或收紧约束 = MAJOR |
| **Schema** | 与本规范的 MAJOR.MINOR 对齐，PATCH 独立 |
| **Package** | 遵循 PEP 440，与本规范无关 |

> **[TL-11.1-1]** A change is Breaking if a downstream consumer could compute a silently wrong result without any error being raised.

**判据不是「字段名变没变」，是「下游会不会静默算错」。** 一个字段从「合力模长」改义为「法向分量」就是这种情况：数值合法、单位正确、不报错，但物理含义不同。

### 11.2 弃用

三阶段：Active → Deprecated（保留键名，可读，新数据不可用）→ Removed（下一 MAJOR）。

> **[TL-11.2-1]** A deprecated field MUST remain readable for at least one MAJOR version.

### 11.3 迁移

> **[TL-11.3-1]** A migration tool MUST NOT infer a value that cannot be determined from the source data.

> **[TL-11.3-2]** A migration tool MUST NOT discard a source value that can be relocated to an extension container with preserved semantics.

> **[TL-11.3-3]** A migration report MUST record, for every non-automatic change: the original field name, original value, original unit, original method, target location, and reason.

> **[TL-11.3-4]** A value that cannot be migrated MUST be set to `null` with `unknown_for_migration`, not converted.

**不能推断 + 不能丢失**，两条都要。只写「不能推断」会导致工具把不确定的值丢掉；只写「不能丢失」会导致工具为了保留而瞎猜。

**一个具体例子**：旧格式里一个字段可能既表示法向力、又表示合力模长，二者在语义上不同。即使它的值恰好等于 `‖force_vector‖`，也无法确定它对应哪个法向。此时必须置 `null` 加 `unknown_for_migration`，把原始数值迁到 `sensor_specific` 并在审计中记录——而不是挑一个看起来合理的解释填进去。

**迁移审计的最小结构**：

```json
{
  "migration": {
    "source_spec_version": "<源规范版本>",
    "changes": [
      {
        "original_field": "<string>",
        "original_value": "<any>",
        "original_unit": "<string>",
        "original_method": "<string>",
        "target_location": "<字段路径或 sensor_specific 键>",
        "reason": "<string>"
      }
    ]
  }
}
```

---

## 12 符合性检查清单

本节把第 4–11 章的 MUST 整理为可直接实现的检查项。每一行引用条款号，校验器应能逐项给出 `pass` / `error` / `warning` / `not_verified`。

**检查项与条款是多对多关系，不是一一对应。**

- 一条条款可能被多个检查项覆盖（例如 TL-7.3-2 同时被 B-03 和 B-04 检查）
- 一个检查项可能覆盖多条条款（例如 A-01 同时验证 TL-4.4-1 与第 5 章各字段的键存在性）
- 部分条款只能人工或语义审查，无法自动化为检查项（例如 TL-9.5-5「不得用 `sensor_specific` 承载本可表达为核心字段的量」需要人工判断）
- 本节**不追求**把每条条款逐一映射成一个检查项

> **[TL-12-1]** Every testable normative requirement MUST have explicit test coverage and recorded evidence. The mapping between requirements and tests MAY be many-to-many.

> **[TL-12-2]** A requirement that cannot be automated MUST be identified as such, and MUST state what manual or semantic review it requires.

**为什么不做一一对应**：强行一一对应会逼出两类坏测试——为了凑数而写的空壳测试，和把语义判断硬编码成字符串匹配的脆弱测试。标准要的是「每条可测试要求都有证据」，不是「每条要求都有编号相同的测试」。

### 12.1 L-A 语法层

| 编号 | 检查 | 条款 | 结果 |
|---|---|---|---|
| A-01 | 每帧包含全部 8 个核心字段键 | TL-4.4-1 | error |
| A-02 | 所有数值为有限值（非 NaN / Inf） | TL-4.3-1 | error |
| A-03 | `contact` ∈ {true, false, null} | TL-5.1-1 / TL-5.1-5 | error |
| A-04 | `slip_event` ∈ {true, false, null} | TL-5.6-2 | error |
| A-05 | `contact_centroid` 恰好 2 个有限数值 | TL-5.2-1 | error |
| A-06 | `force_vector` 恰好 3 个有限数值 | TL-5.4-1 | error |
| A-07 | `torque_vector` 恰好 3 个有限数值 | TL-5.5-1 | error |
| A-08 | `slip_velocity` 恰好 2 个有限数值 | TL-5.7-1 | error |
| A-09 | `normal_force` ≥ 0（非 null 时） | TL-5.3-1 | error |
| A-10 | `temperature` 为有限数值 | TL-5.8-1 | error |
| A-11 | `contact_region` ∈ 七值闭集（非 null 时） | TL-6.2-1 | error |
| A-12 | `texture_class` ∈ 六值闭集（非 null 时） | TL-6.3-1 | error |
| A-13 | 字段名全部 `snake_case` | TL-10.1-3 | error |
| A-14 | 单位代码属于附录 A | TL-4.2-1 | error |
| A-15 | 数据集级元数据未覆盖字段单位 | TL-4.2-2 | error |

### 12.2 L-B 语义层

| 编号 | 检查 | 条款 | 结果 |
|---|---|---|---|
| B-01 | 每个核心字段都声明了能力 | TL-7.1-1 | error |
| B-02 | 能力为 `false` 的字段值为 `null` | TL-7.3-1 | error |
| B-03 | 能力为 `true` 且值为 `null` 时，有显式状态 | TL-7.3-2 | error |
| B-04 | 能力为 `true` 且值为 `null` 时，状态不是 `unsupported` | TL-7.3-4 | error |
| B-05 | 显式状态与能力声明不矛盾 | TL-4.5-3 | error |
| B-06 | 值非 null 时不携带 `not_acquired` / `invalid` / `not_annotated` | TL-7.2-5 | error |
| B-07 | 原生数据不出现 `unknown_for_migration` | TL-7.2-1 / TL-7.2-3 | error |
| B-08 | 出现迁移态时，有迁移审计且记录源规范版本 | TL-7.2-2 | error |
| B-09 | 每个非 null 核心字段有 `field_provenance` 条目 | TL-9.2-1 | error |
| B-10 | 来源类型携带该类必需信息 | TL-9.3-2 | error |
| B-11 | 核心字段不出现未定义的来源类型（无 `proxy`） | TL-9.3-1 | error |
| B-12 | `slip_event` 来源不是 `direct_measurement` | TL-5.6-1 | error |
| B-13 | 非 null 字段的必需上下文齐全 | TL-9.4-1 / TL-9.4-2 | error |
| B-14 | `normal_force` 与 `\|F·n\|` 一致（两者都提供时） | TL-5.3-3 | error / not_verified |
| B-15 | 原生数据不出现弃用字段的非 null 值 | TL-6.5-1 / TL-6.5-2 | error |
| B-16 | 迁移数据出现弃用字段时记 warning | TL-6.5-2 | warning |
| B-17 | `contact` 与 `contact_centroid` 的有无不一致 | TL-5.2-4 | warning |
| B-18 | `slip_event` 非 true 却给了 `slip_velocity` | TL-5.7-4 | warning |
| B-19 | 多实例数据集的帧都带 `instance_id`，且已在 `instances` 声明 | TL-9.6-1 | error |
| B-20 | 单传感器数据集不出现 `instance_id` | TL-9.6-1 | error |
| B-21 | 同一实例的 `time_base` 不变 | TL-9.7-4 | error |
| B-22 | `timestamp_s` 单调不减 | TL-9.7-3 | error |
| B-23 | `time_base` 是四个允许值之一 | TL-9.7-2 | error |

### 12.3 L-C 坐标层

| 编号 | 检查 | 条款 | 结果 |
|---|---|---|---|
| C-01 | 向量字段引用的 frame 存在 | TL-8.1-1 / C-1 | error |
| C-02 | frame 声明包含六个必需键 | TL-8.1-2 | error |
| C-03 | `dimension` ∈ {2, 3}，且轴集合匹配 | TL-8.1-3 / C-4 | error |
| C-04 | `frame_type` 是四个允许值之一 | TL-8.2-1 / C-2 | error |
| C-05 | `handedness` 是 `right` | TL-8.2-2 / C-3 | error |
| C-06 | 每个轴声明了含义 | TL-8.3-1 | error |
| C-07 | `contact_centroid` 引用 `dimension = 2` frame | TL-5.2-3 / C-5 | error |
| C-08 | `slip_velocity` 引用 `dimension = 2` 切平面 frame | TL-5.7-2 / C-5 / C-7 | error |
| C-09 | `force_vector` 引用 `dimension = 3` frame | TL-5.4-2 / C-6 | error |
| C-10 | `torque_vector` 引用 `dimension = 3` frame | TL-5.5-2 / C-6 | error |
| C-11 | `torque_vector` 非 null 时有 `reference_point` | TL-5.5-3 / C-8 | error |
| C-12 | `reference_point` 与力矩同系、单位为 `mm` | TL-5.5-5 / C-8 | error |
| C-13 | 声明 `contact_interface_local` 时提供 `n` | TL-5.3-9 / C-9 | error |
| C-14 | `n` 的模长在 `1 ± 1e-3` 内 | TL-5.3-4 / C-10 | error |
| C-15 | `n` 与 `force_vector` 同系 | TL-5.3-3 | error |
| C-16 | 变换声明了方向、表示法、元素顺序、单位 | TL-8.4-4 / C-12 | error |
| C-17 | `sensor_surface_nominal` 时 z 轴标为 `nominal_surface_normal` | TL-8.3-2 / C-11 | warning |

### 12.4 L-D 扩展层

| 编号 | 检查 | 条款 | 结果 |
|---|---|---|---|
| D-01 | Extended 等级下 `sensor_specific` 条目包含五键 | TL-9.5-2 | error |
| D-02 | 派生 / 推断值有 `method_id` | TL-9.3-4 | error |
| D-03 | `raw_sensor_values` 只含原始读数 | TL-9.5-4 | error |
| D-04 | `sensor_specific` 未承载本可表达为核心字段的量 | TL-9.5-5 | error |
| D-05 | 语义不明的值使用 `unit: "1"` 并说明 | TL-9.5-6 | error |

**等级判定**：A + B + C 全部通过 = Core；A + B + C + D 全部通过 = Extended；只有 A 通过 = Structural（不得声明符合）。

---

## 附录 A 单位与 UCUM 代码

### A-1 核心字段单位

| 量 | UCUM | 常见错误写法 |
|---|---|---|
| 力 | `N` | `newton`、`N `（带空格） |
| 力矩 | `N.m` | `N·m`（中点）、`Nm` |
| 长度 | `mm` | `millimeter`、`Millimetre`、`pixel` |
| 速度 | `mm/s` | `mm/sec`、`mm s-1` |
| 时间 | `s` | `sec`、`ms`（未换算） |
| 温度 | `Cel` | `°C`、`C`、`celsius` |
| 无量纲 | `1` | 空字符串、`null`、`dimensionless` |

A-1 只列核心字段使用的单位。核心字段的单位由字段名唯一确定（TL-4.2-2），生产者在数据里不写单位。

### A-2 扩展字段单位

`sensor_specific` 的键名由生产者自定义，单位不可能从键名唯一确定，因此其条目自带 `unit` 字段（TL-9.5-2），取值限于下表。本表只收「物理含义已确立、且 UCUM 有标准码」的量；含义未确立的量按 TL-9.5-6 记 `1`，不得凭猜测赋物理单位。

| 量 | UCUM | 常见错误写法 | 引入依据 |
|---|---|---|---|
| 压力 | `kPa` | `KPa`、`kpa`、`kilopascal`、`千帕` | 压力阵列传感器的 SDK 原始输出即 kPa |
| 面积 | `mm2` | `mm²`、`mm^2`、`sqmm`、`平方毫米` | 接触面积统计（taxel 面积求和，平方毫米） |

A-1 与 A-2 的并集即实现中允许的完整单位集。向 A-2 新增单位需同时满足三条，缺一不加：

1. 该量在真实数据中实际出现，不是预留
2. UCUM 有对应标准码（按 UCUM 语法，幂用后缀数字表示，故面积是 `mm2` 而非 `mm²`）
3. 该码不会被误用为其他量纲（`px`、`count`、`raw` 这类非物理量一律按 TL-9.5-6 记 `1`，不进入本表）

---

## 附录 B 闭集枚举

| 字段 | 值 |
|---|---|
| `contact` | `true` / `false` / `null` |
| `slip_event` | `true` / `false` / `null` |
| `normal_reference` | `sensor_surface_nominal` / `contact_interface_local` / `measurement_axis` |
| `centroid_method` | `geometric` / `pressure_weighted` |
| `measurement_target` | `sensor_body` / `contact_interface` / `object` |
| `frame_type` | `sensor_local` / `robot_link` / `robot_base` / `world` |
| `dimension` | `2` / `3` |
| `handedness` | `right` |
| `time_base` | `dataset_start` / `session_start` / `unix_epoch` / `device_clock` |
| `rotation_representation` | `quaternion` / `matrix_3x3` / `euler_zyx` |
| `calibration` | `calibrated` / `estimated` |
| 可用性状态（核心） | `not_acquired` / `invalid` / `unsupported` / `unknown_for_migration`（仅迁移） |
| 可用性状态（扩展） | `not_annotated` / `not_applicable` |
| 来源类型 | `direct_measurement` / `derived_measurement` / `model_inference` / `human_annotation` / `externally_supplied` |
| `contact_region`（扩展，7 值） | `palmar` / `digital` / `lateral` / `proximal` / `distal` / `dorsal` / `other` |
| `texture_class`（扩展，6 值） | `smooth` / `rough` / `granular` / `fibrous` / `sticky` / `slippery` |

---

## 附录 C 字段速查与判定流程

本附录供实现者使用：C.1 是写生产者时的字段对照表，C.2 是写校验器时的等级判定流程。

### C.1 字段速查

**核心字段（8 个，键必须存在）**：

| 字段 | 数据类型 | 单位 | 坐标维度 | 坐标系键名 | 非 null 时必需上下文 | 来源限制 |
|---|---|---|---|---|---|---|
| `contact` | 三态布尔 | — | — | — | — | 人工标注时需 `annotator_id` |
| `contact_centroid` | 数组，2 个数值 | `mm` | 2 | `contact_centroid_frame` | `centroid_method`（`pressure_weighted` 时加权重来源） | — |
| `normal_force` | 标量 | `N` | — | — | `normal_reference`（`contact_interface_local` 时加 `normal_vector`；`measurement_axis` 时加角容差） | — |
| `force_vector` | 数组，3 个数值 | `N` | 3 | `force_vector_frame` | — | — |
| `torque_vector` | 数组，3 个数值 | `N.m` | 3 | `torque_vector_frame` | `reference_point` | — |
| `slip_event` | 三态布尔 | — | — | — | `method_id` | 禁止 `direct_measurement` |
| `slip_velocity` | 数组，2 个数值 | `mm/s` | 2 | `slip_velocity_frame` | — | — |
| `temperature` | 标量 | `Cel` | — | — | `measurement_target` | — |

**非核心字段（4 个活跃 + 3 个弃用）**：

| 字段 | 类别 | 数据类型 | 单位 | 词表 |
|---|---|---|---|---|
| `manipulation_phase` | Context Extension | 字符串 | — | 开放词表（建议 6 值） |
| `contact_region` | Context Extension | 字符串 | — | 闭集 7 值 |
| `texture_class` | Semantic Extension | 字符串 | — | 闭集 6 值 |
| `object_deformation` | Semantic Extension | 标量 | `mm` | — |
| `force_magnitude` | 弃用 | 标量 | `N` | — |
| `confidence` | 弃用 | 标量 | `1` | — |
| `compliance_level` | 弃用 | 字符串 | — | — |

**三个容易记错的点**：

- 坐标系键名是 `<字段名>_frame`，只在字段非 null 时必需；值为 null 时该键可以省略
- `slip_event` 的 `method_id` 属于「必需上下文」，不是「来源条目里的可选字段」——它在 `field_provenance` 里，但它是必需项
- 弃用字段在原生数据里必须为 `null` 或省略；写任何非 null 值都是 error

### C.2 等级判定流程

校验器按下列顺序执行。每一步若产生 `error` 级发现，立即停止并返回对应等级。

```
输入：一个数据集记录 R
输出：Report { achieved_level, conformant, findings[] }

1  findings ← []
2  执行 L-A 全部检查项（A-01 … A-15），把结果并入 findings
3  若 findings 含 severity = error：
       achieved_level ← null
       conformant     ← false
       返回 Report
4  执行 L-B（B-01 … B-23）与 L-C（C-01 … C-17），把结果并入 findings
5  若本轮新增的 findings 含 error：
       achieved_level ← "structural"
       conformant     ← false
       返回 Report
6  执行 L-D（D-01 … D-05），把结果并入 findings
7  若本轮新增的 findings 含 error：
       achieved_level ← "core"
       conformant     ← true
       返回 Report
8  achieved_level ← "extended"
   conformant     ← true
   返回 Report
```

**四条必须注意的判定细节**：

| 细节 | 说明 |
|---|---|
| `achieved_level = null` | 连语法层都没过。此时不得报告任何等级 |
| `structural` 不是符合 | `conformant` 必须为 `false`。TL-10.2-2 明确禁止把 Structural 当作符合 |
| `warning` 不阻断升级 | 只有 `error` 会终止流程。`warning` 与 `not_verified` 都并入 findings 但不改变等级 |
| `not_verified` 不阻断 | 证据不足既不是通过也不是失败，不参与等级判定，但必须在报告中列出 |

**报告的最小结构**：

```json
{
  "achieved_level": "extended | core | structural | null",
  "conformant": true,
  "findings": [
    {
      "code": "NORMAL_FORCE_MISMATCH",
      "clause": "TL-5.3-3",
      "path": "frames[0].normal_force",
      "value": 3.13,
      "severity": "error"
    }
  ]
}
```

`severity` 取 `error` / `warning` / `not_verified` 三者之一，与 10.4 的三态对应。

### C.3 一个最小实现需要哪些部件

| 部件 | 职责 | 对应章节 |
|---|---|---|
| Schema 常量 | 15 个字段名、8 个核心字段、数据类型、单位码、闭集枚举 | 5、6、附录 A、附录 B |
| 语法校验器 | 键存在、类型、长度、枚举、有限值 | 12.1 |
| 语义校验器 | 能力/值/状态三角、来源完整性、上下文齐全 | 12.2 |
| 坐标校验器 | frame 存在性、维度匹配、轴语义、法向向量 | 12.3 |
| 扩展校验器 | `sensor_specific` 结构化、`method_id` | 12.4 |
| 等级判定器 | 按 C.2 流程算出 `achieved_level` | 10.2、C.2 |
| 序列化器 | 原生结构 → TLabel 记录，保证键全在、null 不丢 | 4.4、10.1 |
| 反序列化器 | TLabel 记录 → 内部结构，保留状态与来源 | 10.1 |
| 迁移器 | 旧格式 → V3.0，不推断、不丢失、留审计 | 11.3 |

这九个部件不依赖任何外部实现。任何语言、任何平台，按本文件都能各自实现一套，且两套实现的判定结果应当一致。

---

## 附录 D 示例

### D.1 完整记录：单传感器，力不可得

```json
{
  "session_id": "run-001",
  "time_base": "dataset_start",
  "frames_of_reference": [
    {
      "frame_id": "sensor_surface_2d",
      "dimension": 2,
      "frame_type": "sensor_local",
      "handedness": "right",
      "axes": {"x": "tangential_1", "y": "tangential_2"},
      "reference_object": "sensor_sensitive_surface"
    }
  ],
  "capabilities": {
    "contact": true,
    "contact_centroid": true,
    "normal_force": false,
    "force_vector": false,
    "torque_vector": false,
    "slip_event": true,
    "slip_velocity": false,
    "temperature": false
  },
  "frames": [
    {
      "timestamp_s": 0.033,
      "contact": true,
      "contact_centroid": [12.4, 8.7],
      "contact_centroid_frame": "sensor_surface_2d",
      "normal_force": null,
      "force_vector": null,
      "torque_vector": null,
      "slip_event": false,
      "slip_velocity": null,
      "temperature": null,
      "field_provenance": {
        "contact": {"type": "direct_measurement"},
        "contact_centroid": {
          "type": "derived_measurement",
          "centroid_method": "pressure_weighted",
          "weighting_quantity": "taxel_pressure",
          "method_id": "vendor:centroid_v1"
        },
        "slip_event": {
          "type": "model_inference",
          "method_id": "vendor:slip_threshold_v1"
        }
      }
    }
  ]
}
```

**此例的合规要点**：

- 8 个核心字段键全部存在（TL-4.4-1）
- 8 个字段全部声明了能力（TL-7.1-1）
- `contact_centroid` 引用 `dimension = 2` 的坐标系（TL-5.2-3、C-5）
- 能力为 `false` 的 5 个字段，值均为 `null`，且省略了状态（TL-7.3-3）
- `contact_centroid` 非 null，声明了计算方法与权重来源（TL-5.2-5、TL-5.2-6）
- `timestamp_s` 的原点由 `time_base: dataset_start` 声明（TL-9.7-2）

### D.2 片段：有三维力但无法确定法向

```json
{
  "contact": true,
  "normal_force": null,
  "force_vector": [0.42, -0.18, 3.10],
  "force_vector_frame": "sensor_0",
  "field_status": {
    "normal_force": "not_acquired"
  },
  "field_provenance": {
    "force_vector": {"type": "direct_measurement"},
    "normal_force": {
      "type": "derived_measurement",
      "note": "contact normal undetermined; sensor frame z-axis is nominal surface normal only"
    }
  }
}
```

**这是本规范最核心的场景**：有三维力，但不知道法向，所以 `normal_force` 是 `null`。**不许用 `‖F‖ = 3.13` 填充。**

### D.3 片段：曲面指尖，局部法向已知

```json
{
  "contact": true,
  "normal_force": 3.13,
  "force_vector": [0.42, -0.18, 3.10],
  "force_vector_frame": "sensor_0",
  "field_provenance": {
    "normal_force": {
      "type": "derived_measurement",
      "normal_reference": "contact_interface_local",
      "normal_vector": [0.130, -0.008, 0.991],
      "method_id": "myproject:local_normal_from_curvature_v1"
    }
  }
}
```

**计算过程**：

```
F = [0.42, -0.18, 3.10]     （sensor_0 系）
n = [0.130, -0.008, 0.991]  （同一系）

F · n = 0.42×0.130 + (-0.18)×(-0.008) + 3.10×0.991
      = 0.0546 + 0.00144 + 3.0721
      = 3.12814

‖n‖ = 0.999522          （|‖n‖ − 1| = 4.8e-4 ≤ 1e-3，满足 TL-5.3-4）

normal_force = |F · n| = 3.13 N
```

**注意**：`n` 必须是单位向量。若 `n` 未归一化，投影结果会被 `‖n‖` 放大。本例的 `n` 在容差内；超出 `1 ± 1e-3` 即验证失败（C-10）。

### D.4 片段：多接触点，法向不一致

```json
{
  "contact": true,
  "normal_force": null,
  "force_vector": [1.20, 0.30, 4.80],
  "force_vector_frame": "sensor_0",
  "field_status": {
    "normal_force": "not_acquired"
  },
  "field_provenance": {
    "force_vector": {"type": "direct_measurement"},
    "normal_force": {
      "type": "derived_measurement",
      "note": "two contact regions with distinct local normals; no single normal validly represents the aggregate (TL-5.3-11)"
    }
  },
  "sensor_specific": {
    "contact_patches": {
      "value": [
        {"centroid": [11.2, 7.9], "normal": [0.05, 0.02, 0.998], "force": 2.6},
        {"centroid": [24.8, 15.1], "normal": [0.31, -0.12, 0.943], "force": 2.2}
      ],
      "unit": "1",
      "definition": "per-patch contact geometry; structure is sensor-specific",
      "method_id": "myproject:patch_segmentation_v1",
      "namespace": "myproject"
    }
  }
}
```

**这个例子说明什么**：两个接触区域的局部法向不同（`[0.05, 0.02, 0.998]` 与 `[0.31, -0.12, 0.943]`，夹角约 15°）。把它们合成一个三维力再乘一个法向，得到的数没有物理意义。所以 `normal_force` 是 `null`，逐接触片的信息进 `sensor_specific`。

### D.5 片段：最小合规记录

```json
{
  "session_id": "min-001",
  "time_base": "unix_epoch",
  "frames_of_reference": [],
  "capabilities": {
    "contact": true,
    "contact_centroid": false,
    "normal_force": false,
    "force_vector": false,
    "torque_vector": false,
    "slip_event": false,
    "slip_velocity": false,
    "temperature": false
  },
  "frames": [
    {
      "timestamp_s": 1764547200.0,
      "contact": true,
      "contact_centroid": null,
      "normal_force": null,
      "force_vector": null,
      "torque_vector": null,
      "slip_event": null,
      "slip_velocity": null,
      "temperature": null,
      "field_provenance": {
        "contact": {"type": "direct_measurement"}
      }
    }
  ]
}
```

**这是能通过 Core 级验证的最小记录**：只有一个接触开关，其余字段全部声明为不支持。`frames_of_reference` 为空数组是合法的——没有任何向量字段引用坐标系。`slip_event` 为 `null` 且能力为 `false`，按 TL-7.3-3 可省略状态。

---

**本文件结束。** 共 12 章、4 个附录，规范性条款编号 `TL-x.y-n`，错误码 38 个，闭集枚举 16 组。

一个实现者读完本文件，应能独立完成：定义数据结构、写出生产者、写出消费者、写出四层校验器、算出符合性等级、完成旧格式迁移。若某处仍无法实现，那是本文件的缺陷，请指出具体条款。

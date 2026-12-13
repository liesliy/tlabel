<div align="center">

# 🦞 TLabel

**统一的触觉数据标注标准与工具集**

加载任意传感器 · 统一格式标注 · 多框架导出

[![PyPI](https://img.shields.io/pypi/v/tlabel?color=e85d75&label=PyPI)](https://pypi.org/project/tlabel/)
[![Python](https://img.shields.io/pypi/pyversions/tlabel)](https://pypi.org/project/tlabel/)
[![License](https://img.shields.io/pypi/l/tlabel)](LICENSE)
[![Downloads](https://img.shields.io/pepy/dt/tlabel?color=blue)](https://pepy.tech/projects/tlabel)
[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.22227847.svg)](https://doi.org/10.5281/zenodo.22227847)
[![English](https://img.shields.io/badge/README-English-blue)](README.md)

</div>

---

## TLabel 是什么？

每个触觉传感器都有自己的数据格式，不同传感器之间无法直接对比或融合。TLabel 定义了一套**统一的标注 Schema**（8 个核心字段 + 4 个扩展字段，3 级符合性），让异构传感器自动输出兼容的语义标注——类比**触觉数据的 Unicode**。

```
 GelSight .pkl ──┐                        ┌── JSON（V3 原生）
 PaXini .h5 ─────┤   TLabel 适配器         ├── FTP-1 Zarr
 Daimon .parquet─┤   ─────────────────►   └── LeRobot v2.1/v3.0
 VTouch .h5 ─────┤
 任意格式 ────────┘
```

**核心特点：**
- **统一语义标注** — 8 个核心字段覆盖接触、几何、力、滑移、温度，另有 4 个可选扩展
- **能力声明** — 每个适配器明确声明能标什么、不能标什么
- **三级符合性** — Structural / Core / Extended，不同传感器按自身能力参与；只有 Core 或 Extended 可以声明符合
- **跨传感器兼容** — 统一输出格式，支持直接对比和融合

---

## 快速开始

```bash
pip install tlabel
```

```python
import tlabel

# 加载数据（自动识别传感器格式）
data = tlabel.load("path/to/data")

# 内置 demo（无需任何文件）
data = tlabel.demo("gelsight")

# 查看标注元数据
print(data.describe())

# 交互式标注面板（Jupyter 中英双语）
data.review()

# 导出
data.export("output.json")
data.export_ftp1("out.zarr")
```

```bash
# CLI
tlabel list                    # 查看所有已注册适配器
tlabel info gelsight           # 适配器详情与声明的核心字段
tlabel validate data.json      # Schema 合规性检查
```

### 可选依赖

```bash
pip install tlabel[gelsight]   # GelSight / DIGIT
pip install tlabel[paxini]     # PaXini PXCap
pip install tlabel[daimon]     # Daimon DM-TacClaw
pip install tlabel[ftp1]       # FTP-1 导出（zarr）
pip install tlabel[all]        # 全部安装
```

---

## Schema — 8 个核心字段，3 级符合性

TLabel V3.0 定义 **8 个核心字段** 和 4 个可选扩展字段。三级符合性说明一份数据实际满足到哪一步：

| 等级 | 检查范围 | 是否算符合 |
|:----:|---------|-----------|
| **Structural** | 只查键、类型、单位代码 | ❌ **不是**符合等级（TL-10.2-2） |
| **Core** | Structural + 能力/值/状态一致性、字段级来源、测量上下文、坐标语义、扩展容器结构、多实例与时间语义 | ✅ 符合 |
| **Extended** | Core + 每条 `sensor_specific` 完全结构化（五键形式，TL-9.5-3） | ✅ 符合 |

**核心字段（8）**：`contact` · `contact_centroid` · `normal_force` · `force_vector` · `torque_vector` · `slip_event` · `slip_velocity` · `temperature`

**扩展字段（4）**：`manipulation_phase` · `contact_region` · `texture_class` · `object_deformation`

**V3 已废弃（3）**：`force_magnitude` · `confidence` · `compliance_level` —— 仍可解析以兼容老数据，但不再属于核心契约。`force_magnitude` 是合力模长、不是法向力 |F·n|；`confidence` 和 `compliance_level` 在 V3 无对应字段。

📖 完整维度规范 → [docs/tlabel-format.md](docs/tlabel-format.md)

---

## 支持的传感器

**数据集适配器**（离线加载，13 个）：GelSight/DIGIT · Daimon DM-TacClaw · PaXini PXCap · UniVTAC（兼容旧版 `*_gsmini` 与新版 `*_tactile` 两种 HDF5 触觉键）· TacQuad/AnyTouch · VTouch · ToucHD-Force/AnyTouch 2 · YCB-Slide · SynTouch BioTac · 他山科技 Tashan TS-F-A · XELA uSkin/UniTac-NV · Grabette · SharpaDex

**实时适配器**（硬件直连，2 个）：PaXini GEN3 · Daimon DM-Tac

运行 `tlabel info <适配器名>` 查看它声明了哪些核心字段；运行 `tlabel validate <文件>` 查看一份数据实际达到哪一级。

📖 添加新传感器仅需 ~30 分钟 — Fork [contrib/adapter-template/](contrib/adapter-template/)

---

## 架构

```
┌─────────────────────────────────────────────────┐
│  Layer 1: Schema                                │
│  8 个核心字段 + 3 级符合性                      │
├─────────────────────────────────────────────────┤
│  Layer 2: Adapters                              │
│  DataAdapterBase │ SensorAdapterBase             │
│  （15 个内置：13 数据集 + 2 实时）                │
├─────────────────────────────────────────────────┤
│  Layer 3: Downstream                            │
│  特征派生 · 数据增强 · 导出                       │
│  PredictEngine · FTP-1 · LeRobot · JSON (V3)   │
└─────────────────────────────────────────────────┘
```

---

## LeRobot 集成

TLabel 提供与 [LeRobot](https://github.com/huggingface/lerobot) 格式的双向转换器，无缝集成 LeRobot 生态。

### LeRobot → TLabel

将 LeRobot parquet 数据转换为 TLabel，用于标注和质量评估：

```python
from tlabel.converters import lerobot_to_tlabel

# 加载 LeRobot episode 并转换为 TLabel
data = lerobot_to_tlabel("path/to/lerobot_episode/")

# 交互式标注
data.review()  # 中英双语标注面板

# 导出标注结果
data.export("annotated_tlabel.json")
```

### TLabel → LeRobot

将 TLabel 标注转换回 LeRobot 格式，用于训练：

```python
from tlabel.converters import tlabel_to_lerobot

# 将 TLabel 标注转换为 LeRobot parquet 格式
tlabel_to_lerobot(
    "annotated_tlabel.json",
    "path/to/lerobot_episode/",
    tactile_field="observation.tactile",
)
```

### 完整示例

```python
import tlabel
from tlabel.converters import lerobot_to_tlabel, tlabel_to_lerobot

# 1. 加载 LeRobot 数据
lerobot_data = lerobot_to_tlabel("my_robot_episode/")

# 2. 交互式标注（可选）
lerobot_data.review()

# 3. 导出为 TLabel 格式查看
lerobot_data.export("tlabel_annotations.json")

# 4. 转换回 LeRobot 格式（包含标注）
tlabel_to_lerobot("tlabel_annotations.json", "my_robot_episode/")
```

### 依赖要求

```bash
pip install tlabel[lerobot]  # 或：pip install pyarrow
```

## 论文

**TLabel: A Unified Annotation Framework for Cross-Sensor Tactile Manipulation Data**

*Xi Luo, Sheng Wu*（牛宿科技）

已投稿至 *SoftwareX*, 2026. 稿件编号: SOFTX-S-26-01665

[[PDF]](paper/tlabel-softwarex.pdf) · LaTeX 源码：[`paper/`](paper/)

---

## 引用

```bibtex
@software{tlabel2026,
  title  = {TLabel: A Sensor-Agnostic Tactile Data Annotation Toolkit and Format Standard},
  author = {Wu, Sheng and Luo, Xi},
  year   = {2026},
  url    = {https://github.com/liesliy/tlabel}
}
```

---

## 文档

| 文档 | 说明 |
|------|------|
| [TLabel 格式规范](docs/tlabel-format.md) | 完整标注 Schema 规范 |
| [标注方法论](docs/annotation-spec.md) | 标注方法与指南 |
| [设计文档](docs/DESIGN.md) | 核心设计决策与架构 |

---

## 参与贡献

TLabel 天生可扩展，30 分钟即可添加你的传感器适配器。详见 [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 许可证

[MIT](LICENSE) © 2026 牛宿科技

---

<div align="center">

**如果 TLabel 对你有帮助，欢迎给个 ⭐**

[⭐ Star](https://github.com/liesliy/tlabel/stargazers) · [📦 PyPI](https://pypi.org/project/tlabel/) · [💬 Discord](https://discord.gg/2ab8EWaBM)

**技术服务：** 定制适配器开发 · 数据管线咨询 · 具身智能工具链
**联系：** 微信 `wxid_olqx5z6trmtn21` · 邮箱 `luoxi@touchlabelai.cn`

</div>

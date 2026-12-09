"""TouchLabel AI — 触觉数据的跨传感器语义标准（TLabel V3.0）

TLabel 定义触觉数据中核心语义字段的**含义**、表达约束、能力声明、数据可用性
和来源信息，让不同物理原理、不同数据结构的触觉传感器能用共同的语义模型
描述其观测结果。

分层（正本 §1.4）：

    Layer 1  Schema      正本第 5、6 章的字段定义     →  ``tlabel.v3``
    Layer 2  Adapter     原始数据 → Layer 1 的映射    →  ``tlabel.adapters``
    Layer 3  Derivation  任务特定派生（不属于本包）   →  不提供

边界：本包把**任意触觉传感器的原始信号翻译成 Layer 1 记录，并保证翻译过程
没有撒谎**。译完交出去，怎么用是调用方的事。不做特征提取、不做质量评分、
不做「这份数据能不能用」的判断——那取决于任务，不取决于数据本身。

典型用法：

    import tlabel

    data = tlabel.load("gelsight.pkl")   # Layer 2：原始数据 → 内存工作对象
    ds   = tlabel.to_v3(data)            # Layer 1：内存对象 → 规范结构
    rpt  = tlabel.assess(ds)             # 校验：这份数据实际达到哪一级

    print(rpt.achieved_level)            # "core" / "extended" / "structural"
    for f in rpt.errors:
        print(f.clause, f.path, f.message)

**``tlabel.v3`` 是规范本身的可执行版本**，产出的 dict 就是正本 10.1 定义的结构。
``tlabel.core`` 里的 ``TLabelData`` / ``TLabelFrame`` 是**内存工作对象**，
不是对外契约——对外契约只有正本和 ``v3`` 的结构。
"""

from tlabel._version import __version__

# ════════════════════════════════════════════════════════════════════
# Layer 1 — Schema：规范的数据结构与校验
# ════════════════════════════════════════════════════════════════════

#: TLabel V3.0 参考实现：schema / validator / migrate。
#: 产出的 dict 就是正本 10.1 结构，校验按正本 10.3 四层执行。
from . import v3

# 内存工作对象。被 adapters / export / viewer 等内部模块广泛使用，
# 但**不是**对外契约——要交出规范结构，走 ``to_v3()``。
from tlabel.core.loader import load
from tlabel.core.types import TLabelData, TLabelFrame, EpisodeLabel


def to_v3(data, **kwargs):
    """把 ``TLabelData`` 转成 V3 dataset dict（正本 10.1 结构）。

    参数：
        data: ``TLabelData`` 实例。
        **kwargs: 透传给 ``v3.serialize.from_tlabel_data()``。常用项：

            ``provenance``
                数据集级来源信息（设备型号、固件、序列号、标定）。
                正本 TL-9.1-1 要求。
            ``field_provenance``
                字段级来源，形如
                ``{"normal_force": {"type": "direct_measurement",
                                    "sensor_or_channel_id": "gen3/0"}}``。
                **不传就不填**——本包不编造来源。
            ``frames_of_reference``
                坐标系声明列表。不传时，若数据里有向量字段，
                ``assess()`` 会报 ``FRAME_NOT_DECLARED``。
            ``capabilities`` / ``session_id`` / ``instances`` / ``time_base``

    返回：
        dict。顶层键为 ``spec_version`` / ``time_base`` / ``capabilities`` /
        ``frames`` / ``provenance``，以及（仅在需要时出现的）``session_id`` /
        ``frames_of_reference`` / ``transforms`` / ``instances`` / ``notes``。

        其中 ``notes`` **不是规范的一部分**，记录桥接过程中丢了什么
        （某字段转不过去、某能力映射不上、某 primitive 标注被丢弃等）。
        它的存在是诚实，不是缺陷——静默丢弃比多一个键严重得多。
    """
    from tlabel.v3.serialize import from_tlabel_data

    return from_tlabel_data(data, **kwargs)


def assess(dataset):
    """对 V3 dataset 跑全层校验，算出它**实际达到**哪一级。

    对应正本 TL-10.2-1 / TL-10.2-4：等级从数据自己的 ``capabilities`` 和
    ``field_status`` 计算得出，不读任何存储的等级字段。

    参数：
        dataset: ``to_v3()`` 的返回值，或任何符合正本 10.1 的 dict。

    返回：
        ``v3.Report``。关键属性：
            ``achieved_level``  ``"structural"`` / ``"core"`` / ``"extended"`` / ``None``
            ``conformant``      能否声明「符合 TLabel V3.0」
            ``errors`` / ``warnings``   ``Finding`` 列表，每条带 ``clause`` 和 ``path``
            ``not_performed``   因前置条件不满足而没跑的检查
    """
    from tlabel.v3.validator import assess as _assess

    return _assess(dataset)


def validate(dataset, level="core"):
    """按**指定**层级校验，不判级。

    与 ``assess()`` 的区别：``assess()`` 跑遍所有层级再告诉你结果；
    ``validate()`` 只跑你指定的那一层，快，但不告诉你「实际能达到几级」。

    参数：
        dataset: 符合正本 10.1 的 dict。
        level: ``"structural"`` / ``"core"`` / ``"extended"``。

    返回：
        ``v3.Report``。
    """
    from tlabel.v3.validator import validate as _validate

    return _validate(dataset, level=level)


#: 把「这个传感器能说什么」拼成一份：能力声明 + 实际给了什么 + 为什么没给
#: + 坐标系 + 实际达到的等级。**不做评价**——数据够不够用取决于任务。
from tlabel.describe import Description, describe


# ════════════════════════════════════════════════════════════════════
# Layer 2 — Adapter：传感器原始数据 → Layer 1
# ════════════════════════════════════════════════════════════════════

# ``load()`` 已在上面导出。适配器注册表按需取用：
#     from tlabel.core.registry import list_adapters, get_adapter
# 不在这里导出，因为 ``list_adapters()`` 会触发全部 adapter 的 import
# （含 cv2 / h5py / pyarrow 等可选依赖），不该由 ``import tlabel`` 承担。

# ════════════════════════════════════════════════════════════════════
# Layer 3 — 辅助工具：不属于标准
# ════════════════════════════════════════════════════════════════════
#
# 以下模块做的是「任务特定的派生」——primitive 推断、事件检测、数据增强、
# 质量评分、场景模板。正本 TL-1-5 明确禁止把这类产物写进 TLabel 文档，
# 所以它们和 ``to_v3()`` 之间没有通道。
#
# 它们仍然保留在包里，是因为对标注工作流有用；但**不是** TLabel 标准的一部分，
# 下游不该依赖它们的输出做跨传感器互通。

from tlabel.core.primitive import (
    PrimitiveAnnotation, PRIMITIVE_PRESETS, PRIMITIVE_COLORS,
    DEFAULT_PRIMITIVE_SUBSET, GRASP_SUBTYPES, is_valid_primitive,
)
from tlabel.core.taxonomy import (
    TaxonomyConfig, PrimitiveRule, get_default_taxonomy, get_full_taxonomy,
)
from tlabel.core.events import TactileEvent, EVENT_PRESETS
from tlabel.demo import demo, list_demos


# 重依赖懒加载：sklearn / joblib / pyarrow 不该由 ``import tlabel`` 承担。
def __getattr__(name):
    if name == "PredictEngine":
        from tlabel.predict.engine import PredictEngine
        return PredictEngine
    if name == "PredictConfig":
        from tlabel.predict.engine import PredictConfig
        return PredictConfig
    if name == "PredictResult":
        from tlabel.predict.engine import PredictResult
        return PredictResult
    if name == "QualityScorer":
        from tlabel.quality.scorer import QualityScorer
        return QualityScorer
    if name == "BatchProcessor":
        from tlabel.batch.processor import BatchProcessor
        return BatchProcessor
    if name == "TLabelBatchPanel":
        from tlabel.viewer.batch_panel import TLabelBatchPanel
        return TLabelBatchPanel
    if name == "AugmentEngine":
        from tlabel.augment.engine import AugmentEngine
        return AugmentEngine
    raise AttributeError(f"module 'tlabel' has no attribute {name!r}")


def augment(data, methods, params=None, seed=None):
    """对 ``TLabelData`` 应用数据增强，返回新的 ``TLabelData``。

    Layer 3 工具，不属于标准。增强产出的数据要进 TLabel 文档，
    仍须走 ``to_v3()`` 重新声明能力与来源。
    """
    return data.augment(methods, params, seed=seed)


__all__ = [
    # ── Layer 1：Schema（标准）────────────────────────────────────
    "v3",              # 规范的可执行版本：schema / validator / migrate
    "to_v3",           # TLabelData → V3 dataset dict
    "assess",          # 全层校验，算出实际达到的等级
    "validate",        # 按指定层级校验
    "describe",        # 「这个传感器能说什么」——声明的那一半
    "Description",     # describe() 的返回类型
    "load",            # 读文件 → TLabelData
    "TLabelData",      # 内存工作对象（非对外契约）
    "TLabelFrame",     # 内存工作对象（非对外契约）
    "EpisodeLabel",    # 回合级标签

    # ── Layer 3：辅助工具（不属于标准）────────────────────────────
    "PrimitiveAnnotation", "PRIMITIVE_PRESETS", "PRIMITIVE_COLORS",
    "DEFAULT_PRIMITIVE_SUBSET", "GRASP_SUBTYPES", "is_valid_primitive",
    "TaxonomyConfig", "PrimitiveRule", "get_default_taxonomy", "get_full_taxonomy",
    "TactileEvent", "EVENT_PRESETS",
    "PredictEngine", "PredictConfig", "PredictResult",
    "QualityScorer", "BatchProcessor", "TLabelBatchPanel",
    "AugmentEngine", "augment",

    # ── 元信息 ───────────────────────────────────────────────────
    "demo", "list_demos", "__version__",
]

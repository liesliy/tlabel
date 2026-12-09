"""
TLabel 数据导出器

唯一出口：**V3 规范结构 JSON**（TL-10）。

v3.0 起 V2 的三种出口（json / csv / hdf5）全部移除。原因不是「新旧」，
是 V2 的字段集本身带语义错误——``force_magnitude`` 是合力模长不是法向力
|F·n|、``centroid_x/y`` 是归一化坐标不是 mm、``confidence`` 与
``compliance_level`` 在 v3.0 已无对应字段。把它们继续写出去，等于让下游
拿到一份看着合规、实际语义错的文件，而且错在字段名看不出来的地方。

TL-10.1-1 规定 JSON 是规范的参考编码。V3 的嵌套 dataset（capabilities /
provenance / frames_of_reference / 帧级 field_status）只有 JSON 能完整表达，
所以现阶段只出 JSON。

CSV / HDF5 这类扁平载体**不是被否定**——TL-10.6-1/2/3 明确为它们规定了
null 编码、列到字段的映射、sentinel 声明。但它们必须按 V3 的 8 个核心字段
重新设计（列名带轴后缀 + 每字段一列 ``_status``），不能沿用 V2 的 20 列。
等这条设计落地再加回来。
"""

import json
import numpy as np
from pathlib import Path

from tlabel.core.types import TLabelData


# V2 时代的出口名。保留是为了给出清楚的报错，不是还支持它们。
_REMOVED_FORMATS = ("csv", "hdf5", "h5")


class NumpyEncoder(json.JSONEncoder):
    """处理numpy类型的JSON序列化"""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return super().default(obj)


def export_data(data: TLabelData, output_path: str, format: str = "auto", **kwargs):
    """
    导出 TLabelData 为 V3 规范结构 JSON

    参数:
        data: TLabelData 实例
        output_path: 输出路径
        format: ``"v3"`` / ``"json"`` / ``"auto"`` 三者等价，都写 V3 结构。
            ``"json"`` 保留为别名，因为 v3.0 之前它的语义就是「写 JSON」，
            只是内容从 V2 换成了 V3——载体没变，结构变了。
        **kwargs: 透传给 ``from_tlabel_data()``（``provenance`` /
            ``field_provenance`` / ``frames_of_reference`` / ``time_base`` /
            ``capabilities`` / ``session_id`` / ``instances``），以及
            ``include_notes``（默认 True）。

    关于 ``auto``：
        一律判 V3。不再按后缀分流——现在只有一个出口，后缀分流没有意义，
        而且会让「.csv 写出来其实是 JSON」这种事重新出现。
    """
    fmt = (format or "auto").lower()

    if fmt in ("v3", "json", "auto"):
        return _export_v3_json(data, output_path, **kwargs)

    if fmt in _REMOVED_FORMATS:
        raise ValueError(
            f"导出格式 {format!r} 已移除。TLabel v3.0 起只输出 V3 规范结构 JSON，"
            f"因为 V2 的字段集（force_magnitude / centroid_x / confidence 等）"
            f"与 v3.0 的语义和单位不一致，写出去会误导下游。"
            f"如需扁平表格，请等 TL-10.6 的 V3 列设计落地。"
        )

    raise ValueError(
        f"不支持的导出格式: {format}，可选: v3, json, auto（三者等价）"
    )


def _export_v3_json(data: TLabelData, output_path: str, *,
                    include_notes: bool = True, **kwargs):
    """导出为 V3 dataset JSON（TL-10 规范结构）。

    走 ``tlabel.v3.serialize.from_tlabel_data()``：它在内存里把 V2 的
    ``TLabelData`` 桥接成 V3 嵌套结构，本函数只负责落盘。

    Args:
        data: ``TLabelData`` 实例。
        output_path: 输出路径。无后缀时补 ``.json``。
        include_notes: 是否把 ``notes`` 键写进文件。默认 **True**。

            ``notes`` 记录桥接过程中丢了什么（某字段转不过去、某能力映射
            不上等），**不是规范的一部分**。默认保留的理由是：丢弃信息
            比多一个键重要得多，静默删掉等于让调用方以为转换无损。需要
            产出「纯规范产物」时显式传 False。
        **kwargs: 透传给 ``from_tlabel_data()``。

    返回:
        写出的文件路径字符串。

    注意:
        本函数**不做任何语义修正**，也不跑校验。数据里语义错的字段
        （比如把合力模长填进 normal_force）原样写出，由 ``assess()``
        报出来。writer 的职责是搬运，不是判断对错。
    """
    from tlabel.v3.serialize import from_tlabel_data

    path = Path(output_path)
    if not path.suffix:
        path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)

    dataset = from_tlabel_data(data, **kwargs)

    if not include_notes:
        dataset.pop("notes", None)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    return str(path)


__all__ = ["export_data", "NumpyEncoder"]

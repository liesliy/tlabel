"""第 9.6 节 —— 能力是实例属性，不是数据集属性。

TL-9.6-3 要求 `capabilities` 和 device-level `provenance` 限定在恰好一个实例。
这条最容易被实现成「数据集级能力表 + 所有帧共用」，因为单传感器场景下两者
长得完全一样。差别只在多实例数据上显形：两个手指共用一个能力表时，其中一个
没有的能力，另一个也不被承认。

TL-7.1-2 是同一条规则的另一种表述：能力声明的作用域至多一个通道或实例，
不得用一个对象覆盖实际能力不同的多个通道。在当前数据结构下，前半句由「能力
写在实例里」自动满足——所以校验器能做的是另一半：实例既然声明了能力表，
这张表就必须完整，否则缺的那几个字段会静默继承数据集级。
"""

from __future__ import annotations

from conftest import (CORE_CAPS, assert_accepted, base_dataset, base_frame,
                      run)


def _caps(**overrides):
    c = dict(CORE_CAPS)
    c.update(overrides)
    return c


def _ds_with_two_instances(second_caps=None):
    """两个实例，第二个可选地声明自己的能力表。

    第一个实例始终不声明能力——它代表「继承数据集级」这条常见路径。
    """
    ds = base_dataset()
    second = {"instance_id": "b"}
    if second_caps is not None:
        second["capabilities"] = second_caps
    ds["instances"] = [{"instance_id": "a"}, second]
    return ds


def _frame_of(instance_id):
    fr = base_frame()
    fr["instance_id"] = instance_id
    return fr


# ─────────────────────────────────────────────────────────────
# 按实例解析能力
# ─────────────────────────────────────────────────────────────


def test_instance_without_capability_rejects_value():
    """TL-9.6-3 / 7.3-1：实例 b 声明自己没有 `force_vector` 能力，这一帧却给了值。

    按数据集级能力判会放行——数据集级说有能力。能力是实例属性，b 的帧就该
    按 b 的能力判。这条数据在真实场景里长这样：两个手指型号不同，一个带
    三轴力敏、一个只有单轴，却共用一份数据集级能力表。
    """
    ds = _ds_with_two_instances(_caps(force_vector=False))
    rep = run(_frame_of("b"), ds)
    hits = [f for f in rep.findings if f.clause == "TL-7.3-1"]
    assert hits, (
        f"期望按实例 b 的能力拒掉 force_vector，实际："
        f"{[(f.code, f.clause, f.path) for f in rep.findings]}"
    )
    assert any(f.path.endswith(".force_vector") for f in hits), (
        f"拒的应是 force_vector，实际命中：{[f.path for f in hits]}"
    )


def test_instance_inheriting_dataset_capabilities_is_accepted():
    """TL-9.6-3 的对照：同一份数据，帧属于实例 a（继承数据集级能力）。

    这条是上面那条的配对。它证明校验器是按「帧所属实例」判，不是按「数据集
    里最严的那个实例」判——后者会让能力不同的多实例数据集里，能力强的那个
    实例的帧也被误杀。
    """
    ds = _ds_with_two_instances(_caps(force_vector=False))
    rep = run(_frame_of("a"), ds)
    assert not [f for f in rep.findings if f.clause == "TL-7.3-1"], (
        f"实例 a 继承数据集级能力（有 force_vector），不该被拒："
        f"{[(f.code, f.clause, f.path) for f in rep.findings]}"
    )


def test_instance_without_own_capabilities_is_accepted():
    """TL-9.6-3 的边界：实例不声明 `capabilities`，继承数据集级。

    这是绝大多数多实例数据集的实际写法。把「没声明」当成「没有能力」，
    会让所有多实例数据集全灭。
    """
    ds = _ds_with_two_instances()
    assert_accepted(_frame_of("b"), ds)


def test_single_instance_with_own_capabilities_is_accepted():
    """TL-9.6-3 的边界：单实例也可以自己声明能力表，不强制继承。

    规范说 `capabilities` 在实例里是「否」（非必填），没说不许写。
    """
    ds = base_dataset()
    ds["instances"] = [{"instance_id": "only", "capabilities": _caps()}]
    assert_accepted(_frame_of("only"), ds)


# ─────────────────────────────────────────────────────────────
# 实例能力表的完整性
# ─────────────────────────────────────────────────────────────


def test_incomplete_instance_capability_table_is_rejected():
    """TL-7.1-1 / 9.6-3：实例声明了能力表，就必须把八个核心字段都声明完。

    写一半的实例能力表，剩下的一半会静默继承数据集级——而数据集级描述的是
    「这台设备」的能力，不是「这个实例」的。缺的键既不能当 false 也不能当
    true，只能报出来。这里声明了 1 个字段，缺 7 个。
    """
    ds = _ds_with_two_instances({"contact": True})
    rep = run(_frame_of("b"), ds)
    hits = [
        f for f in rep.findings
        if f.clause == "TL-7.1-1" and f.path.startswith("instances[1]")
    ]
    assert len(hits) == 7, (
        f"实例 b 声明了 8 个核心字段中的 1 个，应报 7 条缺键，实际 {len(hits)} 条："
        f"{[f.path for f in hits]}"
    )


def test_complete_instance_capability_table_is_accepted():
    """TL-7.1-1 的对照：实例把八个核心字段声明完，就不该报缺键。

    配上面那条用。只测反例的话，一个「永远报缺键」的实现也能通过。
    """
    ds = _ds_with_two_instances(_caps())
    rep = run(_frame_of("b"), ds)
    hits = [
        f for f in rep.findings
        if f.clause == "TL-7.1-1" and f.path.startswith("instances[1]")
    ]
    assert not hits, f"能力表已完整，不该报缺键：{[f.path for f in hits]}"

"""锁住 ``tlabel export --episode-index`` 透传给适配器这条链路。

2026-12-11 发现：``cmd_export`` 调的是 ``adapter.load(args.input)``，
``episode_index`` 只被塞进了导出器的元数据，从没传给适配器。后果是
``tlabel export --episode-index 5`` 导出的仍然是 episode 0 的帧，**而且不报错**。

v3.0 把一个 chunk 的多个 episode 打进同一个 parquet，适配器全靠这个参数
过滤行——不传就等于静默导出错数据。19 个适配器全受影响，其中 3 个
（daimon_dataset / grabette / sharpadex）签名里带 ``episode_index``。

三个测试各锁一件事：

1. 签名里有 ``episode_index`` → 必须传进去
2. 签名里没有 → 静默跳过，不报错
3. 适配器内部抛 ``TypeError`` → 不许当成「签名不匹配」重试（那会拿默认
   参数再跑一遍，把真错误变成看起来成功的错结果）
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tlabel.core import registry  # noqa: E402


# =============================================================================
# 记录型假适配器
# =============================================================================

class _RecordingAdapter:
    """签名带 episode_index，记录收到什么值后立刻中断"""

    calls: list = []

    def __init__(self):
        pass

    def load(self, path, episode_index=0, **kwargs):
        _RecordingAdapter.calls.append(episode_index)
        raise RuntimeError("__stop__")


class _NoEpisodeAdapter:
    """签名既没有 episode_index、也没有 **kwargs（模拟 16 个老适配器）"""

    calls: list = []

    def __init__(self):
        pass

    def load(self, path):
        _NoEpisodeAdapter.calls.append("<absent>")
        raise RuntimeError("__stop__")


class _KwargsAdapter:
    """没有显式 episode_index 但有 **kwargs——能接住，应该传进去"""

    calls: list = []

    def __init__(self):
        pass

    def load(self, path, **kwargs):
        _KwargsAdapter.calls.append(kwargs.get("episode_index", "<absent>"))
        raise RuntimeError("__stop__")


class _TypeErrorInsideAdapter:
    """签名带 episode_index，但内部抛 TypeError"""

    calls: list = []

    def __init__(self):
        pass

    def load(self, path, episode_index=0, **kwargs):
        type(self).calls.append(episode_index)
        raise TypeError("适配器内部真正的类型错误")


@pytest.fixture
def run_export(monkeypatch, tmp_path):
    """跑一次 ``tlabel export``，返回退出码"""

    def _run(adapter_cls, name, extra_argv=()):
        monkeypatch.setitem(registry._ADAPTERS, name, adapter_cls)
        from tlabel import cli

        argv = ["tlabel", "export", str(tmp_path), str(tmp_path / "out.json"),
                "--adapter", name, *extra_argv]
        monkeypatch.setattr(sys, "argv", argv)
        return cli.main()

    return _run


# =============================================================================
# 测试
# =============================================================================

class TestEpisodeIndexPassthrough:
    def test_passes_episode_index_to_adapter(self, run_export, tmp_path):
        _RecordingAdapter.calls = []
        run_export(_RecordingAdapter, "_rec_ep", ["--episode-index", "5"])
        assert _RecordingAdapter.calls == [5], (
            "episode_index 没传给适配器——这正是 2026-12-11 修掉的 bug："
            "export --episode-index 5 会静默导出 episode 0 的帧")

    def test_default_is_none_not_zero(self, run_export):
        """不传 --episode-index 时，适配器用自己签名里的默认值，CLI 不干预"""
        _RecordingAdapter.calls = []
        run_export(_RecordingAdapter, "_rec_ep2")
        # 适配器默认 0；关键是 CLI 没显式传（否则会把适配器自己的默认值覆盖掉）
        assert _RecordingAdapter.calls == [0]

    def test_skips_adapter_without_parameter(self, run_export):
        """签名里既没有 episode_index 也没有 **kwargs：静默跳过，
        不能因为命令行多给了个参数就崩掉"""
        _NoEpisodeAdapter.calls = []
        run_export(_NoEpisodeAdapter, "_no_ep", ["--episode-index", "3"])
        assert _NoEpisodeAdapter.calls == ["<absent>"]

    def test_passes_through_kwargs_adapter(self, run_export):
        """签名只有 **kwargs 的适配器能接住这个参数，应该传"""
        _KwargsAdapter.calls = []
        run_export(_KwargsAdapter, "_kw_ep", ["--episode-index", "7"])
        assert _KwargsAdapter.calls == [7]

    def test_does_not_swallow_adapter_typeerror(self, run_export):
        """适配器内部抛 TypeError 时不许重试。

        用 ``try/except TypeError`` 兜底的写法会把真错误当成「签名不匹配」，
        拿默认参数再跑一遍——结果要么二次报错，要么静默成功但数据是错的。
        """
        _TypeErrorInsideAdapter.calls = []
        rc = run_export(_TypeErrorInsideAdapter, "_te_ep",
                        ["--episode-index", "2"])
        assert rc == 1, "内部 TypeError 应该让 export 失败"
        assert _TypeErrorInsideAdapter.calls == [2], (
            f"适配器收到 {_TypeErrorInsideAdapter.calls}。期望恰好一次、"
            "带 episode_index=2；若出现两次，说明 TypeError 被当成"
            "「签名不匹配」又拿默认参数跑了一遍")

#!/usr/bin/env python3
"""
符合性用例执行器（参考实现）

读取 `cases.yaml`，对每个用例调用一个 TLabel 校验器，比对预期结果。

**这是参考执行器，不是规范的一部分。**
`cases.yaml` 是纯数据，与任何实现无关。第三方实现不需要运行本脚本，
也不需要安装 tlabel —— 按下面的契约自己跑即可。

## 向量契约（第三方实现照这个跑）

**输入**：`case["input"]` 里有 `dataset`，以及 `frame` 或 `frames` 之一。
按 `assembly` 规则组装成待校验数据集：

    有 frame  → {"frames": [frame], **dataset}
    有 frames → {"frames": frames, **dataset}

**判定**：

| `kind` | 期望 |
|---|---|
| `positive` | 实现**不应报任何 error**（防止校验器过严） |
| `negative` | 实现的 error code 集合**必须包含** `expect.code`（防止校验器过松） |

`negative` 用例的数值合法、类型正确、单位正确，**语义错误**。
一个只查 JSON Schema 的校验器会把这些全部放行 —— 这正是它们存在的意义。

## 用法

    python conformance/run_cases.py                  # 用同级 ../tlabel-repo
    python conformance/run_cases.py --repo /path     # 指定实现
    TLABEL_REPO=/path python conformance/run_cases.py
    python conformance/run_cases.py --list           # 只列向量，不执行（零依赖）

退出码：0 全部符合预期；1 有不符合；2 找不到实现。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:  # pragma: no cover
    print("需要 PyYAML 才能读 cases.yaml：pip install pyyaml", file=sys.stderr)
    sys.exit(2)

HERE = Path(__file__).resolve().parent
SPEC_DIR = HERE.parent
DEFAULT_REPO = SPEC_DIR.parent / "tlabel-repo"

NO_IMPL_HINT = """\
找不到 TLabel 参考实现（tlabel-repo）。

本脚本是【参考执行器】，只用于拿参考实现跑一遍向量自测。
你的实现不需要它 —— cases.yaml 是纯数据，按下面的契约自己跑即可：

  组装：有 frame  → {"frames": [frame], **dataset}
        有 frames → {"frames": frames, **dataset}
  判定：kind == positive → 不应报任何 error
        kind == negative → error code 集合必须包含 expect.code

指定实现路径：
  python run_cases.py --repo /path/to/your/impl
  TLABEL_REPO=/path/to/your/impl python run_cases.py

只查看向量内容（不需要任何实现）：
  python run_cases.py --list
"""


def resolve_repo(arg: Optional[str]) -> Optional[Path]:
    """按 参数 → 环境变量 → 同级 ../tlabel-repo 的顺序找实现。"""
    if arg:
        p = Path(arg).expanduser().resolve()
        return p if p.is_dir() else None
    env = os.environ.get("TLABEL_REPO")
    if env:
        p = Path(env).expanduser().resolve()
        return p if p.is_dir() else None
    return DEFAULT_REPO if DEFAULT_REPO.is_dir() else None


def load_cases(path: Path) -> List[Dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = []
    for key, group in data.items():
        if not key.startswith("group_"):
            continue
        for case in group.get("cases") or []:
            case["_group"] = key
            case["_group_name"] = group.get("name", "")
            cases.append(case)
    return cases


def build_dataset(case: Dict[str, Any]) -> Dict[str, Any]:
    """按 cases.yaml 的 assembly 规则组装数据集。

    `input.frames` 优先（多帧场景：跨实例、同实例多帧的时间语义），否则把
    单个 `input.frame` 作为唯一元素。两种写法都必须在 assembly 里写明，
    否则第三方实现者只能猜。
    """
    inp = case["input"]
    ds = dict(inp.get("dataset") or {})
    ds["frames"] = list(inp["frames"]) if "frames" in inp else [inp["frame"]]
    return ds


def run_case(validate, case: Dict[str, Any], level: str) -> Tuple[bool, str]:
    ds = build_dataset(case)
    report = validate(ds, level=level)
    expect = case.get("expect") or {}
    kind = case.get("kind")

    if kind == "positive":
        if report.ok:
            return True, "通过"
        got = ", ".join(f"{f.code}@{f.path}" for f in report.errors)
        return False, f"正例被判失败：{got}"

    want = expect.get("code")
    if want is None:
        return False, "反例未声明 expect.code"
    if want in report.codes:
        return True, f"按预期报出 {want}"
    got = ", ".join(report.codes) or "（无 error）"
    return False, f"期望 {want}，实际 {got}"


def list_cases(cases: List[Dict[str, Any]]) -> None:
    """打印全部向量，不需要任何实现。"""
    for case in cases:
        kind = case.get("kind", "?")
        code = (case.get("expect") or {}).get("code", "")
        mark = "正" if kind == "positive" else f"反 {code}"
        print(f"  {case.get('id', '?'):<8} {mark:<32} {case.get('description', '')}")
    n_pos = sum(1 for c in cases if c.get("kind") == "positive")
    print(f"\n共 {len(cases)} 例：正例 {n_pos}，反例 {len(cases) - n_pos}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="TLabel 符合性向量参考执行器",
        epilog="cases.yaml 是纯数据，第三方实现可直接读取，无需运行本脚本。",
    )
    ap.add_argument("--level", default="core", choices=["structural", "core", "extended"])
    ap.add_argument("--repo", help="TLabel 实现所在目录（默认同级 ../tlabel-repo）")
    ap.add_argument("--list", action="store_true", help="只列向量，不执行")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    cases = load_cases(HERE / "cases.yaml")

    if args.list:
        list_cases(cases)
        return 0

    repo = resolve_repo(args.repo)
    if repo is None:
        print(NO_IMPL_HINT, file=sys.stderr)
        return 2

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from tlabel.v3 import validate  # noqa: E402
    except ImportError as e:
        print(f"从 {repo} 导入 tlabel.v3 失败：{e}\n\n{NO_IMPL_HINT}", file=sys.stderr)
        return 2

    passed = failed = 0
    failures: List[str] = []

    for case in cases:
        ok, msg = run_case(validate, case, args.level)
        cid = case.get("id", "?")
        if ok:
            passed += 1
            if args.verbose:
                print(f"  ✓ {cid:<8} {msg}")
        else:
            failed += 1
            line = f"  ✗ {cid:<8} {msg}  — {case.get('description', '')}"
            print(line)
            failures.append(line)

    print()
    print(f"用例总数 {len(cases)}：通过 {passed}，失败 {failed}（level={args.level}, repo={repo}）")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

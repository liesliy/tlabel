#!/usr/bin/env python3
"""发版闸门：在 push 和 upload 之前，机械校验"什么可以公开"。

设计原则：白名单，不是黑名单。
黑名单永远漏——每新增一个文件就漏一次；白名单是"只允许这些，多一个就拦"，
新增文件必须显式登记，登记这个动作本身就是一次"我要不要公开它"的决策。

用法
----
    python scripts/release_gate.py --package /tmp/tlabel-dist     # 查已构建的 wheel + sdist
    python scripts/release_gate.py --git origin/main              # 查待推 commit 新增的文件
    python scripts/release_gate.py --all --package /tmp/tlabel-dist

退出码：0 = 通过；1 = 有违规，禁止发版。

这个脚本本身不含任何内部文件名或内部路径，可以随仓库公开。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# 白名单：唯一的事实源。新增任何文件都必须在这里登记。
# ---------------------------------------------------------------------------

# 允许出现在公开仓库和发行包里的 docs 文件（逐项登记，不接受通配）
PUBLIC_DOCS = {
    "docs/DESIGN.md",
    "docs/annotation-spec.md",
    "docs/robomind_tashan_data_annotation.md",
    "docs/tlabel-format.md",
    "docs/whitepaper.md",
    "docs/spec/README.md",
    "docs/spec/tlabel-spec-v1.md",
    "docs/tutorial-daimon.md",
    "docs/tutorial-gelsight.md",
    "docs/tutorial-grabette.md",
    "docs/tutorial-paxini.md",
    "docs/tutorial-sharpadex.md",
}

# 允许的顶层目录前缀（tlabel/ 是代码，tests/ 是测试，schema/ 是 JSON Schema，
# scripts/ 是开发工具，不进 sdist 但要进 git）
ALLOWED_DIR_PREFIXES = ("tlabel/", "tests/", "schema/", "scripts/")

# 允许的顶层文件
ALLOWED_ROOT_FILES = {
    ".gitignore",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "LICENSE",
    "MANIFEST.in",
    "MIGRATION.md",
    "Makefile",
    "README.md",
    "README_CN.md",
    "VERSION",
    "pyproject.toml",
}

# sdist 里允许出现的构建元数据
ALLOWED_SDIST_META = ("PKG-INFO", "setup.cfg", "tlabel.egg-info/", ".github/")

# wheel 里只允许这些
ALLOWED_WHEEL_META = ("dist-info/", ".data/")

# ---------------------------------------------------------------------------
# 内容扫描规则（通用特征，不含具体内部文件名）
# ---------------------------------------------------------------------------

SECRET_PATTERNS = [
    (r"ghp_[A-Za-z0-9]{36}", "GitHub personal access token"),
    (r"github_pat_[A-Za-z0-9_]{60,}", "GitHub fine-grained token"),
    (r"pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{40,}", "PyPI API token"),
    (r"sk-[A-Za-z0-9]{20,}", "OpenAI-style secret key"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key id"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key block"),
    (r"(?i)\bpassword\s*[:=]\s*['\"][^'\"]{6,}['\"]", "hardcoded password"),
    (r"(?i)\bapi[_-]?key\s*[:=]\s*['\"][^'\"]{12,}['\"]", "hardcoded api key"),
]

# 内部环境特征：本地绝对路径、云端挂载点、内部主机名、内网域名
INTERNAL_PATH_PATTERNS = [
    (r"/Coze/", "云盘挂载路径"),
    (r"/app/data/", "容器内数据路径"),
    (r"/root/\.", "容器内家目录"),
    (r"所有对话", "会话工作区目录名"),
    (r"扣龙虾", "内部工作区名"),
    (r"VM-\d+-\d*-?\w*", "云主机名"),
    (r"privatelink", "内网域名"),
    (r"\.coze\.site", "内部服务域名"),
    (r"touchlabelai\.cn/内部", "内部文档链接"),
]

# 内部话术特征：出现即说明这段文字是写给内部人看的，不是写给公开读者的
INTERNAL_PHRASE_PATTERNS = [
    (r"论文叙事指南", "内部论文写作指引"),
    (r"禁止出现的表述", "内部话术约束"),
    (r"必须按此框架表述", "内部话术约束"),
    (r"BD\s*/\s*README", "内部对外话术清单"),
    (r"跨\s*M\s*个数据集", "未填的论文占位符"),
    (r"要入表|要报项目|客户要看", "内部商务讨论"),
]

TEXT_SUFFIXES = {
    ".md", ".txt", ".rst", ".py", ".yaml", ".yml", ".json",
    ".toml", ".cfg", ".in", ".cff", ".tex", ".bib", "",
}


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checked = 0

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def dump(self) -> int:
        print(f"\n检查了 {self.checked} 个文件")
        if self.warnings:
            print(f"\n警告 {len(self.warnings)} 条：")
            for w in self.warnings[:40]:
                print(f"  ! {w}")
        if self.errors:
            print(f"\n违规 {len(self.errors)} 条 —— 禁止发版：")
            for e in self.errors[:80]:
                print(f"  x {e}")
            if len(self.errors) > 80:
                print(f"  ... 还有 {len(self.errors) - 80} 条")
            return 1
        print("\n闸门通过：没有发现不该公开的内容")
        return 0


def is_allowed_public(rel: str, report: Report) -> bool:
    """判断一个仓库相对路径是否允许公开。"""
    rel = rel.replace("\\", "/").lstrip("./")

    if rel in ALLOWED_ROOT_FILES:
        return True
    if rel.startswith(ALLOWED_DIR_PREFIXES):
        return True
    if rel.startswith("docs/"):
        if rel in PUBLIC_DOCS:
            return True
        report.error(
            f"{rel} 在 docs/ 下但没在 PUBLIC_DOCS 登记。"
            f"要公开就加进 scripts/release_gate.py 的白名单，不公开就移出仓库。"
        )
        return False
    return False


def scan_text(rel: str, data: bytes, report: Report) -> None:
    """扫一个文件的内容特征。"""
    suffix = Path(rel).suffix.lower()

    # 内容完整性：文件被截断补零是真实发生过的发版事故（0.26.0）。
    # 白名单只查"这个文件该不该出现"，不查"这个文件的内容还是不是原样"，
    # 所以坏包能一路过闸门。这里补上内容检查，任何后缀都查。
    n_nul = data.count(b"\x00")
    if n_nul:
        report.error(
            f"{rel}: 含 {n_nul} 个 NUL 字节，文件被截断补零。"
            f"常见原因是在云盘/FUSE 挂载目录上直接构建；"
            f"先用 `git archive HEAD | tar -x -C /tmp/build` 导出到本地磁盘再构建。"
        )
        return

    if suffix not in TEXT_SUFFIXES:
        return
    try:
        text = data.decode("utf-8", errors="ignore")
    except Exception:
        return
    if not text.strip():
        return

    for pat, label in SECRET_PATTERNS:
        for m in re.finditer(pat, text):
            snippet = m.group(0)[:12] + "…"
            report.error(f"{rel}: 疑似{label} -> {snippet}")

    for pat, label in INTERNAL_PATH_PATTERNS:
        for m in re.finditer(pat, text):
            report.error(f"{rel}: 含{label} -> {m.group(0)}")

    for pat, label in INTERNAL_PHRASE_PATTERNS:
        # 只对 docs/ 下的文档报警：CHANGELOG 里出现"移除了某内部章节"是正当的
        # 变更说明，不该被当成内部话术。
        if rel.startswith("docs/") and re.search(pat, text):
            report.warn(f"{rel}: 疑似{label}，确认这段是写给公开读者的")


def check_wheel(path: Path, report: Report) -> None:
    print(f"检查 wheel: {path.name}")
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            report.checked += 1
            if name.startswith("tlabel/") or ".dist-info/" in name or name.startswith(
                ("dist-info/", ".data/")
            ):
                scan_text(name, z.read(name), report)
            else:
                report.error(f"wheel 里出现非 tlabel/ 路径: {name}")


def check_sdist(path: Path, report: Report) -> None:
    print(f"检查 sdist: {path.name}")
    with tarfile.open(path) as t:
        members = [m for m in t.getmembers() if m.isfile()]

        # 顶层目录从成员路径推断，不要从文件名猜——构建产物可能被改过名。
        top = ""
        for m in members:
            if "/" in m.name:
                top = m.name.split("/")[0] + "/"
                break

        for member in members:
            name = member.name
            rel = name[len(top):] if top and name.startswith(top) else name
            report.checked += 1

            if rel.startswith(ALLOWED_SDIST_META):
                continue
            if is_allowed_public(rel, report):
                data = t.extractfile(member)
                scan_text(rel, data.read() if data else b"", report)
            else:
                report.error(f"sdist 里出现未登记文件: {rel}")


def check_git(base: str, report: Report) -> None:
    """检查 base..HEAD 之间**曾经**新增过的所有文件。

    不能用 `git diff base..HEAD` 算净差异：那样"加了又删"的文件会消失，
    但它已经进了 git 历史，推上去就是公开的 —— 恰恰是最危险的情况。
    所以用 --diff-filter=A 把所有历史新增都翻出来。
    """
    print(f"检查 git 变更: {base}..HEAD 之间新增过的文件")
    try:
        out = subprocess.run(
            ["git", "log", "--diff-filter=A", "--name-only",
             "--pretty=format:", f"{base}..HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        report.error(f"git log 失败: {e.stderr.strip()}")
        return

    added = sorted({ln.strip() for ln in out.splitlines() if ln.strip()})
    print(f"  新增过 {len(added)} 个文件")

    for rel in added:
        report.checked += 1
        if not is_allowed_public(rel, report):
            report.error(f"新增文件未登记: {rel}")


def main() -> int:
    ap = argparse.ArgumentParser(description="TLabel 发版闸门")
    ap.add_argument("--package", help="构建产物目录（含 .whl / .tar.gz）")
    ap.add_argument("--git", help="git 基线，例如 origin/main")
    ap.add_argument("--all", action="store_true", help="同时检查包和 git")
    args = ap.parse_args()

    if not (args.package or args.git or args.all):
        ap.print_help()
        return 2

    report = Report()

    if args.package or args.all:
        if not args.package:
            report.error("--all 需要同时提供 --package")
        else:
            d = Path(args.package)
            wheels = sorted(d.glob("*.whl"))
            sdists = sorted(d.glob("*.tar.gz"))
            if not wheels:
                report.error(f"{d} 里没有 .whl")
            if not sdists:
                report.error(f"{d} 里没有 .tar.gz")
            for w in wheels:
                check_wheel(w, report)
            for s in sdists:
                check_sdist(s, report)

    if args.git or args.all:
        check_git(args.git or "origin/main", report)

    return report.dump()


if __name__ == "__main__":
    sys.exit(main())

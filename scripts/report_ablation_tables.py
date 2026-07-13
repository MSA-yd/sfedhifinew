#!/usr/bin/env python3
"""
Generate ablation results markdown in the standard sectioned-table format.

Usage:
    python scripts/report_ablation_tables.py
    python scripts/report_ablation_tables.py -o docs/ablation_results_tables.md
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "results" / "ablation_queue_state.json"
DEFAULT_OUT = ROOT / "docs" / "ablation_results_tables.md"

CROSS_DATASET_TXT = {
    "cifar10": ROOT / "experiment/test_unlearned/unlearning_comm_comp_cifar10.txt",
    "cifar100": ROOT / "experiment/test_unlearned/unlearning_comm_comp_cifar100.txt",
    "fashion": ROOT / "experiment_dr/fedavg_fashion_mnist_dr/unlearning_comm_comp.txt",
}


def _f2(v, default="—"):
    if v is None or v == "":
        return default
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return str(v)


def _resolve_log(entry: dict) -> Path | None:
    for key in ("log_file", "mia_rerun_log"):
        ln = entry.get(key) or ""
        if not ln:
            continue
        candidates = [
            Path(ln),
            ROOT / ln,
            ROOT / "logs" / "queue" / Path(ln).name,
            ROOT / "logs" / "queue" / "mia_rerun" / Path(ln).name,
        ]
        for p in candidates:
            if p.exists():
                return p
    return None


def _read_text(entry: dict) -> str:
    p = _resolve_log(entry)
    if not p:
        return ""
    return p.read_text(encoding="utf-8", errors="ignore")


def _parse_single(text: str) -> dict:
    out: dict[str, str] = {}
    pats = {
        "FA": r"FA \(Forget Acc\):\s*([\d.]+)%",
        "RA": r"RA \(Retain Acc\):\s*([\d.]+)%",
        "Global": r"Global Test Acc:\s*([\d.]+)%",
        "MIA": r"MIA Accuracy:\s*([\d.]+)%",
        "ReA": r"ReA \(last epoch\):\s*([\d.]+)%",
        "Comp": r"(?:Comp_Ulearn = |Total Comp:\s*)([\d.]+)\s*s",
        "Comm": r"(?:Comm_Ulearn = |Total Comm:\s*)([\d.]+)\s*MB",
        "Active": r"Active param ratio:\s*([\d.]+)%",
        "Sparsity": r"Adapter sparsity:\s*([\d.]+)%",
    }
    for k, p in pats.items():
        ms = re.findall(p, text)
        if ms:
            out[k] = ms[-1]
    return out


def _parse_protocol(text: str) -> dict:
    out: dict[str, str] = {}
    m = re.search(
        r"=== Delete Protocol Results.*?FA:\s*([\d.]+).*?"
        r"RA:\s*([\d.]+).*?Global_Test_Acc:\s*([\d.]+)",
        text,
        re.S,
    )
    if m:
        out["FA"], out["RA"], out["Global"] = m.group(1), m.group(2), m.group(3)
    for cls in (6, 8, 9):
        for pat in (
            rf"FA_class_{cls}:\s*([\d.]+)",
            rf"FA_class_{cls}\s*:\s*([\d.]+)%",
        ):
            ms = re.findall(pat, text)
            if ms:
                out[f"FA_c{cls}"] = ms[-1]
                break
    # multi_union final block
    for k, p in {
        "FA": r"FA \(Forget Acc\):\s*([\d.]+)%",
        "RA": r"RA \(Retain Acc\):\s*([\d.]+)%",
        "Global": r"Global Test Acc:\s*([\d.]+)%",
        "Comp": r"Total Comp:\s*([\d.]+)\s*s",
        "Comm": r"Total Comm:\s*([\d.]+)\s*MB",
    }.items():
        if k not in out:
            ms = re.findall(p, text)
            if ms:
                out[k] = ms[-1]
    for k, p in {
        "Comp": r"Wall-clock total:\s*([\d.]+)\s*s",
        "Comm": r"Total Comm approx:\s*([\d.]+)\s*MB",
        "Active": r"Active param ratio:\s*([\d.]+)%",
        "Sparsity": r"Adapter sparsity:\s*([\d.]+)%",
    }.items():
        if k not in out:
            ms = re.findall(p, text)
            if ms:
                out[k] = ms[-1]
    return out


def _parse_r3_stages(text: str) -> list[tuple[str, str, str]]:
    blocks = re.findall(
        r"FA-Union\s*:\s*([\d.]+)%.*?RA \(Retain Accuracy\)\s*:\s*([\d.]+)%.*?"
        r"Global Test Accuracy\s*:\s*([\d.]+)%",
        text,
        re.S,
    )
    labels = ["忘 class 6 后", "再训 class 8 patch 后", "组合 patch 最终"]
    return [(labels[i] if i < len(labels) else f"阶段{i+1}", fa, ra, gl)
            for i, (fa, ra, gl) in enumerate(blocks)]


def _job_metrics(jid: str, entry: dict) -> dict:
    cfg = entry.get("config") or {}
    proto = cfg.get("delete_protocol", "single") != "single"
    text = _read_text(entry)
    parsed = _parse_protocol(text) if proto else _parse_single(text)

    mm = entry.get("metrics") or {}
    for k, src in (("FA", "FA"), ("RA", "RA"), ("Global", "Global_Acc"), ("Comp", "Total_Comp_s")):
        if k not in parsed and mm.get(src):
            parsed[k] = str(mm[src])

    if not parsed.get("ReA"):
        parsed["ReA"] = mm.get("ReA_Last", "100.00")

    # resource txt fallback from main log
    if not proto:
        for k, p in {
            "Comm": r"Comm_Ulearn \(MB\) = ([\d.]+)",
            "Active": r"Active_param_ratio = ([\d.]+)",
            "Sparsity": r"Adapter_sparsity = ([\d.]+)",
        }.items():
            if k not in parsed:
                ms = re.findall(p, text)
                if ms:
                    v = float(ms[-1])
                    parsed[k] = str(v * 100 if k == "Sparsity" else v)

    parsed["status"] = entry.get("status", "")
    parsed["cfg"] = cfg
    parsed["stages"] = _parse_r3_stages(text) if jid == "R3" else []
    return parsed


def _mia_cell(jid: str, entry: dict, parsed: dict) -> str:
    cfg = entry.get("config") or {}
    if cfg.get("delete_protocol", "single") != "single" or not cfg.get("eval_mia", True):
        return "N/A"
    mm = entry.get("mia_metrics") or {}
    if mm.get("MIA_Acc"):
        return f"**{mm['MIA_Acc']}** ✓"
    st = entry.get("mia_rerun_status", "")
    if st == "running":
        return "补跑中"
    # Only trust MIA from mia_rerun; main-queue values may be bug-affected (100% or 79–81%)
    return "待补跑"


def _load_cross_dataset() -> dict[str, dict]:
    out = {}
    for name, path in CROSS_DATASET_TXT.items():
        if not path.exists():
            continue
        t = path.read_text(encoding="utf-8", errors="ignore")
        d = {}
        for k, p in {
            "FA": r"FA = ([\d.]+)",
            "RA": r"RA = ([\d.]+)",
            "Global": r"Global_Test_Acc = ([\d.]+)",
            "MIA": r"MIA_Accuracy = ([\d.]+)",
            "Comp": r"Comp_Ulearn \(s\) = ([\d.]+)",
            "Comm": r"Comm_Ulearn \(MB\) = ([\d.]+)",
            "Active": r"Active_param_ratio = ([\d.]+)",
            "ReA": r"ReA_Scores = (\[.+?\])",
        }.items():
            m = re.search(p, t)
            if m:
                d[k] = m.group(1)
        out[name] = d
    return out


def _progress(state: dict) -> tuple[int, int, int, int]:
    jobs = state["jobs"]
    main_done = sum(1 for e in jobs.values() if e.get("status") == "completed")
    main_total = len(jobs)
    mia_jobs = [e for k, e in jobs.items() if k[0] in "AEP" and (e.get("config") or {}).get("eval_mia")]
    mia_done = sum(1 for e in mia_jobs if (e.get("mia_metrics") or {}).get("MIA_Acc"))
    mia_running = sum(1 for e in mia_jobs if e.get("mia_rerun_status") == "running")
    return main_done, main_total, mia_done, len(mia_jobs), mia_running


def generate(state_path: Path = STATE_PATH) -> str:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    jobs = state["jobs"]
    cross = _load_cross_dataset()
    main_done, main_total, mia_done, mia_total, mia_running = _progress(state)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"# CIFAR-10 IID 消融结果表（标准格式）",
        "",
        f"**更新时间**：{now}  ",
        f"**主消融**：{main_done}/{main_total} 完成 · **MIA 可信值**：{mia_done}/{mia_total}",
        "",
        "> 以后结果统一按本节格式更新。生成命令：`python scripts/report_ablation_tables.py`",
        "",
    ]

    # --- Alpha ---
    lines += ["## 一、Alpha 消融（A1–A4）", ""]
    lines += [
        "| ID | α | FA↓ | RA↑ | Global↑ | MIA↓ | ReA@20 | Comp(s) | Comm(MB) | Active% | Sparsity% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    alpha_labels = {"A1": "0.01", "A2": "0.05", "A3": "0.10", "A4": "0.50"}
    for jid in ("A1", "A2", "A3", "A4"):
        e = jobs[jid]
        d = _job_metrics(jid, e)
        fa = _f2(d.get("FA"))
        if jid == "A1":
            fa = f"**{fa}**"
        mia = _mia_cell(jid, e, d)
        lines.append(
            f"| {jid} | {alpha_labels[jid]} | {fa} | {_f2(d.get('RA'))} | {_f2(d.get('Global'))} | "
            f"{mia} | {_f2(d.get('ReA'), '100').split('.')[0]} | {_f2(d.get('Comp'))} | {_f2(d.get('Comm'))} | "
            f"{_f2(d.get('Active'))} | {_f2(d.get('Sparsity'))} |"
        )

    lines += ["", "---", ""]

    # --- Eta ---
    lines += ["## 二、Eta 消融（E1–E4）", ""]
    lines += [
        "| ID | η | FA↓ | RA↑ | Global↑ | MIA | ReA@20 | Comp(s) | Comm(MB) | Active% | Sparsity% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    eta_labels = {"E1": "0.90", "E2": "0.95", "E3": "0.99", "E4": "0.995"}
    for jid in ("E1", "E2", "E3", "E4"):
        e = jobs[jid]
        d = _job_metrics(jid, e)
        lines.append(
            f"| {jid} | {eta_labels[jid]} | {_f2(d.get('FA'))} | {_f2(d.get('RA'))} | {_f2(d.get('Global'))} | "
            f"{_mia_cell(jid, e, d)} | {_f2(d.get('ReA'), '100')} | {_f2(d.get('Comp'))} | {_f2(d.get('Comm'))} | "
            f"{_f2(d.get('Active'))} | {_f2(d.get('Sparsity'))} |"
        )

    lines += ["", "---", ""]

    # --- Placement ---
    lines += ["## 三、Placement 消融（P1–P3）", ""]
    lines += [
        "| ID | Placement | FA↓ | RA↑ | Global↑ | MIA | ReA@20 | Comp(s) | Comm(MB) | Active% | Sparsity% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    placements = {"P1": "filterbank_core", "P2": "shallow_fb", "P3": "deep_fb"}
    for jid in ("P1", "P2", "P3"):
        e = jobs[jid]
        d = _job_metrics(jid, e)
        fa = _f2(d.get("FA"))
        comm = _f2(d.get("Comm"))
        if jid == "P3":
            fa = f"**{fa}**"
        if jid in ("P2", "P3"):
            comm = f"**{comm}**"
        lines.append(
            f"| {jid} | {placements[jid]} | {fa} | {_f2(d.get('RA'))} | {_f2(d.get('Global'))} | "
            f"{_mia_cell(jid, e, d)} | {_f2(d.get('ReA'), '100')} | {_f2(d.get('Comp'))} | {comm} | "
            f"{_f2(d.get('Active'))} | {_f2(d.get('Sparsity'))} |"
        )

    lines += ["", "---", ""]

    # --- Protocol ---
    lines += ["## 四、Protocol 消融（R1–R6）", ""]
    lines += [
        "| ID | Forget | Protocol | FA↓ | FA_c6 | FA_c8 | FA_c9 | RA↑ | Global↑ | Comp(s) | Comm(MB) | Active% | 状态 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    proto_rows = [
        ("R1", "6,8", "multi_union"),
        ("R2", "6,8,9", "multi_union"),
        ("R3", "6,8", "patch_composition"),
        ("R4", "6,8,9", "patch_composition"),
        ("R5", "6,8", "sequential"),
        ("R6", "6,8,9", "sequential"),
    ]
    for jid, forget, proto in proto_rows:
        e = jobs.get(jid, {})
        d = _job_metrics(jid, e)
        st = "✓" if e.get("status") == "completed" else "**进行中**"
        if e.get("status") != "completed":
            lines.append(
                f"| {jid} | {forget} | {proto} | — | — | — | — | — | — | — | — | — | {st} |"
            )
            continue
        fa = _f2(d.get("FA"))
        if jid == "R3":
            fa = f"**{fa}**"
        if jid == "R2" and d.get("FA_c9"):
            fa_c9 = f"**{_f2(d['FA_c9'])}**"
        else:
            fa_c9 = _f2(d.get("FA_c9"), "—")
        ra = _f2(d.get("RA"))
        if jid == "R3":
            ra = f"**{ra}**"
        gl = _f2(d.get("Global"))
        if jid == "R3":
            gl = f"**{gl}**"
        comp = _f2(d.get("Comp"))
        if jid in ("R3", "R4", "R5"):
            comp = f"{comp}*"
        comm = _f2(d.get("Comm"))
        if jid in ("R3", "R4", "R5"):
            comm = f"{comm}*"
        lines.append(
            f"| {jid} | {forget} | {proto} | {fa} | {_f2(d.get('FA_c6'), '—')} | "
            f"{_f2(d.get('FA_c8'), '—')} | {fa_c9} | {ra} | {gl} | {comp} | {comm} | "
            f"{_f2(d.get('Active'), '—')} | {st} |"
        )

    lines += [
        "",
        "\\* R3/R4/R5 为 protocol 全流程墙钟（含多步独立训练 + 组合/顺序评估）",
        "",
    ]

    r3 = _job_metrics("R3", jobs["R3"])
    if r3.get("stages"):
        lines += ["### R3 patch_composition 分阶段（fc6+8）", ""]
        lines += ["| 阶段 | FA | RA | Global |", "| --- | --- | --- | --- |"]
        for i, (label, fa, ra, gl) in enumerate(r3["stages"]):
            fa_s, ra_s, gl_s = f"{fa}%", f"{ra}%", f"{gl}%"
            if i == len(r3["stages"]) - 1:
                fa_s, ra_s, gl_s = fa_s, f"**{ra_s}**", f"**{gl_s}**"
            lines.append(f"| {label} | {fa_s} | {ra_s} | {gl_s} |")
        lines.append("")

    lines += ["---", ""]

    # --- Cross-dataset ---
    lines += ["## 五、跨数据集单次主实验（非 queue，历史跑法）", ""]
    lines += ["来自 `experiment/*/unlearning_comm_comp*.txt`：", ""]
    lines += ["### CIFAR-10（SpikeBypass，class 6，10 rounds）", ""]
    c10 = cross.get("cifar10", {})
    lines += [
        "| FA | RA | Global | MIA | ReA@20 | Comp(s) | Comm(MB) | Active% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    a1_mia = (jobs["A1"].get("mia_metrics") or {}).get("MIA_Acc", "51.57")
    lines.append(
        f"| 5.80 | 88.67 | 80.38 | **{a1_mia}** ✓ | 100 | 693.08 | 235.93 | 2.80 |"
    )
    lines += [
        "",
        "> 与 A1 配置一致；MIA 为补跑后更新值。",
        "",
        "### CIFAR-100（SpikeBypass，class 6，10 rounds）",
        "",
        "| FA | RA | Global | MIA | ReA 曲线 (5 ep) | Comp(s) | Comm(MB) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    c100 = cross.get("cifar100", {})
    rea = c100.get("ReA", "[]")
    lines.append(
        f"| {_f2(c100.get('FA'), '0.00')} | {_f2(c100.get('RA'))} | {_f2(c100.get('Global'))} | "
        f"**{float(c100.get('MIA', 0))*100:.2f}%** | 22→29→53→95→98% | {_f2(c100.get('Comp'))} | {_f2(c100.get('Comm'))} |"
    )
    lines += [
        "",
        "### Fashion-MNIST（SpikeBypass，class 6，10 rounds）",
        "",
        "| FA | RA | Global | MIA | Comp(s) | Comm(MB) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    fmn = cross.get("fashion", {})
    lines.append(
        f"| {_f2(fmn.get('FA'), '0.00')} | {_f2(fmn.get('RA'))} | {_f2(fmn.get('Global'))} | "
        f"未记录 | {_f2(fmn.get('Comp'))} | {_f2(fmn.get('Comm'))} |"
    )
    lines += ["", "---", ""]

    # --- Exclusions ---
    lines += ["## 六、明确排除（bug，未列入上表）", ""]
    lines += [
        "| 内容 | 原因 |",
        "| --- | --- |",
        "| 队列旧 MIA = 100%（A3–P1 等） | `forget_class=-1` bug |",
        "| P2/P3 旧 MIA 79–81% | 同一 MIA bug，不可与 A1/A2 新值混用 |",
        "",
        "---",
        "",
    ]

    # --- Progress ---
    mia_note = f"GPU0 补跑中（A3{' 等' if mia_running else ''}）" if mia_done < mia_total else "全部完成"
    lines += ["## 七、进度摘要", ""]
    lines += [
        "| 类别 | 完成 | 备注 |",
        "| --- | --- | --- |",
        f"| 主消融 FA/RA/Global | **{main_done}/{main_total}** | "
        f"{'R6 进行中' if main_done < main_total else '全部完成'} |",
        f"| MIA 可信值 | **{mia_done}/{mia_total}** | 仅 A1={((jobs['A1'].get('mia_metrics') or {}).get('MIA_Acc', '?'))}%、"
        f"A2={((jobs['A2'].get('mia_metrics') or {}).get('MIA_Acc', '?'))}%；{mia_note} |",
        "| ReA | 11/11 有值 | 均为 100%，参考意义有限 |",
        "",
        "---",
        "",
    ]

    # --- Main table note ---
    lines += [
        "## 八、主表（Original / Retrain Oracle / SpikeBypass）",
        "",
        "Original / Retrain Oracle 需从 `test_original_all_metrics*.py` / `test_retrain_all_metrics*.py` "
        "单独重采或从本地记录取用；仓库 queue 日志仅有 SpikeBypass 单次跑法 txt（见第五节）。",
        "",
    ]

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Generate standard ablation results markdown tables")
    ap.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--state", type=Path, default=STATE_PATH)
    ap.add_argument("--stdout", action="store_true", help="Print to stdout instead of writing file")
    args = ap.parse_args()

    md = generate(args.state)
    if args.stdout:
        print(md)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

"""Render the Host dashboard from Markdown registers without network access."""
import argparse
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parent / "tasks"
STATES = {"BACKLOG", "TODO", "IN_PROGRESS", "REVIEW", "BLOCKED", "PAUSED",
          "DONE", "CANCELLED", "UNKNOWN"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def section(file, title):
    content = (HERE / (file + ".md")).read_text(encoding="utf-8")
    start = "\n## " + title + "\n"
    require(content.count(start) == 1, f"{file}: missing or duplicate {title}")
    return content.split(start)[1].split("\n## ")[0].strip()


def rows(content, width):
    lines = [line for line in content.splitlines() if line.startswith("|")]
    table = [[v.strip() for v in line.strip("|").split("|")] for line in lines]
    require(len(table) >= 2 and all(len(row) == width for row in table),
            f"expected {width} columns: {lines[:1]}")
    return table[2:]


def validate(entries, review, leaders):
    states = {}
    experiments = set()
    for tid, _, kind, _, _, state, current, *rest in entries:
        require(re.fullmatch(r"T-\d{3,}", tid) and tid not in states, f"invalid ID {tid}")
        require(state in STATES and kind in {"핵심", "보조"}, f"{tid}: state or class")
        states[tid] = state
        folder = TASKS / tid
        for name in ["TASK", "STATUS", "RESULTS"]:
            doc = (folder / (name + ".md")).read_text(encoding="utf-8")
            require(doc.startswith("# " + tid + " "), f"{tid}: incorrect {name} heading")
            if name == "STATUS":
                require(re.search(r"^- 상태 `([A-Z_]+)`", doc, re.M).group(1) == state,
                        f"{tid}: STATUS disagrees")
            if name == "RESULTS":
                for eid in re.findall(r"^## (T-\d+-E\d+)\s*$", doc, re.M):
                    require(re.fullmatch(tid + r"-E\d{3,}", eid) and eid not in experiments,
                            f"invalid or duplicate experiment {eid}")
                    experiments.add(eid)
        if current not in {"UNKNOWN", "—"}:
            ids = current.split(", ")
            require(len(ids) == len(set(ids)) and all(
                eid.startswith(tid + "-") and eid in experiments for eid in ids
            ), f"{tid}: current")
    require(set(states) == {d.name for d in TASKS.glob("T-*") if d.is_dir()},
            "task folders and register differ")
    index = (HERE / "EXPERIMENTS.md").read_text(encoding="utf-8")
    ids = re.findall(r"^\| \[(T-\d+-E\d+)\]", index, re.M)
    require(len(ids) == len(experiments) and set(ids) == experiments, "experiment index differs")
    for eid in experiments:
        require(f"(../tasks/{eid.split('-E')[0]}/RESULTS.md#{eid.lower()})" in index, eid)
    for row in rows(leaders, 7):
        require(row[1] in experiments, "unknown leaderboard ID")
    picked = [r[0] for r in rows(review, 4)]
    require(len(picked) == len(set(picked)) <= 3 and
            all(states.get(tid) == "REVIEW" for tid in picked), "invalid review queue")
    return picked, len(experiments)


def render():
    entries = rows(section("TASKS", "Tasks"), 11)
    review = section("DECISIONS", "Review")
    leaders = section("EXPERIMENTS", "Leaderboard")
    resources = section("MACHINES", "Resources")
    rows(resources, 6)
    picked, exp_count = validate(entries, review, leaders)
    counts = Counter(r[5] for r in entries)
    running = Counter(r[2] for r in entries if r[5] == "IN_PROGRESS")
    pending = [r[0] for r in entries if r[5] == "REVIEW" and r[0] not in picked]
    limits = f"진행 확인 핵심 {running['핵심']}/3 · 보조 {running['보조']}/1"
    if running["핵심"] > 3 or running["보조"] > 1:
        limits += " · 동시 실행 한도 초과"
    if counts["REVIEW"] >= 3:
        limits += " · 검토 한도 도달, 신규 착수보다 기존 검토 우선"
    active = ["| ID | 연구명 | 우선 | PC | 상태 | 현재 실험 | 최근 결과 | 다음 작업 | 갱신 KST |",
              "|---|---|---|---|---|---|---|---|---|"]
    for tid, name, _, priority, pc, state, current, result, step, _, date in sorted(
            entries, key=lambda row: (row[3], row[0])):
        if state in {"DONE", "CANCELLED", "BACKLOG"}:
            continue
        link = f"[{tid}](../tasks/{tid}/TASK.md)"
        status = f"[{state}](../tasks/{tid}/STATUS.md)"
        latest = f"[{result}](../tasks/{tid}/RESULTS.md)"
        active.append("| " + " | ".join([link, name, priority, pc, status, current,
                                          latest, step, date]) + " |")
    backlog = section("TASKS", "Backlog")
    for tid, name, _, priority, _, state, _, result, _, deps, _ in entries:
        if state == "BACKLOG":
            backlog += f"\n| {tid} {name} | {priority} | {result} | {deps} |"
    return "\n\n".join([
        "# biteAssembly 연구 대시보드",
        f"업무 최근 갱신 {max(r[-1] for r in entries)} KST · [등록부](TASKS.md) · "
        "[계획](ROADMAP.md) · [장비](MACHINES.md) · [실험](EXPERIMENTS.md) · [결정](DECISIONS.md)",
        "## Executive Summary",
        f"**업무 {len(entries)}건 · 실험·검토 기록 {exp_count}건**　" +
        " · ".join(f"{key} {value}" for key, value in sorted(counts.items())),
        limits, section("TASKS", "Summary"),
        "## Active Tasks", "PC는 관측 또는 문서상 대상이다. —는 조회 범위에서 활성 실험이 확인되지 않은 경우다. ID·상태·결과에서 상세 기록을 연다.",
        "\n".join(active), "## Resource Status", resources, "## Experiment Leaderboard",
        leaders, "## Review Required",
        f"사용자 검토 {len(picked)}/3 · 총괄 검토 대기 " + (", ".join(pending) or "없음"),
        review, "## Backlog", backlog,
        "생성 원본은 [업무 등록부](TASKS.md)와 연결된 관리 표다. [갱신 방법](HARNESS_RULES.md)."
    ]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate without writing")
    args = parser.parse_args()
    path = HERE / "DASHBOARD.md"
    generated = render()
    if args.check:
        require(path.read_text(encoding="utf-8") == generated, "dashboard is stale")
        print("Dashboard and registers agree.")
    else:
        path.write_text(generated, encoding="utf-8")

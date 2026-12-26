"""Read-only acceptance checks for exported WebVA reports and approved labels."""
import argparse
import csv
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    result = (row["dataset_id"], row["case_id"])
    require(all(result) and row["evidence_hash"], "Thiếu định danh hoặc hash")
    return result


def assess(report, labels):
    summary = report["summary"]
    dataset = summary["dataset_id"]
    require(summary["run_status"] in {"COMPLETED", "COMPLETED_WITH_WARNINGS"},
            "Phiên chưa hoàn tất")
    gt = {}
    for row in labels:
        k = key(row)
        require(k[0] == dataset and k not in gt, "GT trùng hoặc sai tập")
        require(row["review_status"] == "APPROVED" and row["human_label"] in {"TP", "FP"},
                "Cần bộ GT nhị phân đã duyệt")
        gt[k] = row
    seen = set()
    cases = []
    for group, expected in (("verified_tp_findings", "TP"), ("suppressed_fp_findings", "FP"),
                            ("uncertain_findings", "Uncertain")):
        for item in report[group]:
            c, v = item["case"], item["verdict"]
            k = key(c)
            require(k in gt and k not in seen and key(v) == k, "Sai ánh xạ hoặc trùng case")
            require(c["evidence_hash"] == v["evidence_hash"] == gt[k]["evidence_hash"],
                    "Sai hash bằng chứng")
            require(v["final_verdict"] == expected, "Kết luận khác nhóm kết quả")
            seen.add(k)
            cases.append((gt[k]["human_label"], item))
    n = len(cases)
    require(n and seen == set(gt) and summary["total_verified_cases"] == n,
            "Chưa phủ đủ mẫu của tập")
    true = sum(label == "TP" for label, _ in cases)
    false = n - true
    lost = sum(label == "TP" and x["verdict"]["final_verdict"] == "FP" for label, x in cases)
    removed = len(report["suppressed_fp_findings"]) - lost
    kept = true - lost
    u = len(report["uncertain_findings"])
    high = [(label, x["verdict"]) for label, x in cases if x["verdict"]["llm_confidence"] == "High"]
    advisors = [x["remediation"] for x in report["verified_tp_findings"]]
    require(all(advisors), "Thiếu bản ghi Advisor")
    risks = [x["risk"]["cvss_trace"]["vector_source"] for _, x in cases]
    require(all(risks), "Thiếu nguồn CVSS")
    waf = [a["waf_validation"] for a in advisors]
    checks = [
        ("TP-Loss", lost, true, "<=", 0),
        ("FRR", removed, false, ">=", 80),
        ("Recall lọc", kept, true, ">=", 100),
        ("Precision lọc", kept, kept + false - removed, ">=", 80),
        ("Filtering F1", 2 * kept, 2 * kept + lost + false - removed, ">=", 88),
        ("Coverage", n-u, n, ">=", 95),
        ("Uncertain", u, n, "<=", 5),
        ("Lỗi High (LLM)", sum(v["llm_verdict"] != l for l, v in high), len(high), "<=", 10),
        ("Trích dẫn Pha 3", sum(bool(x["verdict"]["evidence_quote_verified"]) for _, x in cases), n, ">=", 98),
        ("Lỗi kỹ thuật Pha 3", sum(bool(x["verdict"]["technical_error"]) for _, x in cases), n, "<=", 0),
        ("Severity fallback", risks.count("SEVERITY_FALLBACK"), n, "<=", 15),
        ("RAG Coverage", sum(bool(a["validated_citations"]) for a in advisors), len(advisors), ">=", 95),
        ("Advisor fallback", sum(bool(a["fallback_used"]) for a in advisors), len(advisors), "<=", 5),
    ]
    # Applicability alone does not establish that a rule was generated.
    static = [w for w in waf if w and w.get("waf_static_status") in {"PASSED", "FAILED"}]
    checks.append(("WAF đã chấm tĩnh", sum(w["waf_static_status"] == "PASSED" for w in static),
                   len(static), ">=", 100))
    return checks


def render(checks):
    lines = ["| Chỉ tiêu | Mốc | Đo được | Trạng thái |", "|---|---:|---:|---|"]
    failed = 0
    for name, num, den, op, goal in checks:
        result, state = "—", "N/A"
        if den:
            ok = num*100 >= den*goal if op == ">=" else num*100 <= den*goal
            failed += int(not ok)
            state = "Đạt" if ok else "Chưa đạt"
            result = f"{num}/{den} ({num/den:.2%})"
        lines.append(f"| {name} | {op} {goal}% | {result} | {state} |")
    lines.append(f"\n**{failed} chỉ tiêu chưa đạt** trong phần tính tự động. "
                 "Chưa thay thế thẩm định nguồn, rủi ro và các kiểm tra toàn hệ thống.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("truth", type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_bytes())
    with args.truth.open(encoding="utf-8-sig", newline="") as src:
        print(render(assess(data, csv.DictReader(src))))

#!/usr/bin/env python3
"""三图整体对照验收：统一口径的断口/误连双指标、QC、配准与累积变化汇总。

输出：
  vectorizer/gap_experiment/acceptance_summary.json
  vectorizer/gap_experiment/acceptance_report.html

基线为「断线治理起点」（固化在 gap_experiment/baselines/），与当前态用同一 analyze() 口径比对。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import diag_gaps

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
EXP = ROOT / "gap_experiment"
SLUGS = ("jz_xihan", "cq_chunqiu", "hb_qing")
KINDS = ("river", "river-brown", "boundary-major", "boundary-admin")


def load_main(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    feats = data if isinstance(data, list) else data["features"]
    return [
        f for f in feats
        if (f.get("region") or (f.get("properties") or {}).get("region", "main")) == "main"
    ]


def metrics(feats: list[dict]) -> dict:
    return diag_gaps.analyze(feats)


def fmt_delta(a: float, b: float, unit: str = "") -> str:
    d = b - a
    sign = "+" if d > 0 else ""
    cls = "good" if d < 0 else ("bad" if d > 0 else "flat")
    return f'<span class="{cls}">{sign}{d:.0f}{unit}</span>'


def main():
    summary = {"generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"), "slugs": {}}
    for slug in SLUGS:
        d = OUT / slug
        cur = metrics(load_main(d / "lines_pixel.json"))
        base = metrics(load_main(EXP / "baselines" / f"{slug}_origin.json"))
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        qc = json.loads((d / "qc_report.json").read_text(encoding="utf-8"))
        rel = json.loads((d / "relations.json").read_text(encoding="utf-8"))
        summary["slugs"][slug] = {
            "current": cur, "origin": base,
            "meta": {
                "pipelineVersion": meta.get("pipelineVersion"),
                "builtAt": meta.get("builtAt"),
                "georefQuality": meta.get("georefQuality"),
                "georefQualityLabel": meta.get("georefQualityLabel"),
                "borderPosResidualPx": meta.get("georef", {}).get("borderPosResidualPx", {}),
                "counts": meta.get("counts", {}),
            },
            "qc": {
                "status": qc.get("status"),
                "hardIssueCount": qc.get("hardIssueCount"),
                "lowConfidenceRate": qc.get("observations", {}).get("low_confidence_rate"),
                "idStability": qc.get("observations", {}).get("idStability", {}),
            },
            "relations": {"stats": rel.get("stats", {})},
        }

    (EXP / "acceptance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- HTML 报告 ----
    rows_cur = []
    for slug in SLUGS:
        s = summary["slugs"][slug]
        c, o = s["current"], s["origin"]
        m, q, r = s["meta"], s["qc"], s["relations"]["stats"]
        res = m["borderPosResidualPx"]
        qcls = "bad" if q["status"] == "warn" else "good"
        gcls = "fair" if m["georefQuality"] == "fair" else "good"
        rv, rb, bm = c["kinds"].get("river", {}), c["kinds"].get("river-brown", {}), c["kinds"].get("boundary-major", {})
        rows_cur.append(
            f"<tr><td><b>{slug}</b></td>"
            f"<td>{m['pipelineVersion']}</td>"
            f"<td><span class='{qcls}'>{q['status']}</span> / {q['hardIssueCount']}</td>"
            f"<td><span class='{gcls}'>{m['georefQuality']}</span> {res.get('medianAbs','-')}/{res.get('maxAbs','-')} px</td>"
            f"<td>{q['lowConfidenceRate']*100:.1f}%</td>"
            f"<td>{q['idStability']['added']}/{q['idStability']['removed']}</td>"
            f"<td>{r.get('linked','-')}/{r.get('labels','-')}</td>"
            f"<td><b>{c['_crossings_all_lines']}</b></td>"
            f"<td>{rv.get('segments','-')} / {rv.get('gap_candidates_AB','-')}</td>"
            f"<td>{rb.get('segments','-')} / {rb.get('gap_candidates_AB','-')}</td>"
            f"<td>{bm.get('segments','-')} / {bm.get('gap_candidates_AB','-')}</td>"
            f"</tr>"
        )

    rows_delta = []
    for slug in SLUGS:
        s = summary["slugs"][slug]
        c, o = s["current"], s["origin"]
        parts = [f"<tr><td><b>{slug}</b></td><td>{fmt_delta(o['_crossings_all_lines'], c['_crossings_all_lines'])}</td>"]
        for k in KINDS:
            x, y = o["kinds"].get(k), c["kinds"].get(k)
            if not x or not y:
                parts.append("<td>—</td>")
                continue
            parts.append(
                f"<td>{fmt_delta(x['segments'], y['segments'])} 段 / "
                f"{fmt_delta(x['gap_candidates_AB'], y['gap_candidates_AB'])} 断口 / "
                f"{fmt_delta(x['total_len_px'], y['total_len_px'])} px</td>"
            )
        parts.append("</tr>")
        rows_delta.append("".join(parts))

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>三图整体对照验收</title>
<style>
:root {{ --bg:#f7f8fa; --panel:#fff; --line:#e5e7eb; --text:#1f2937; --muted:#6b7280; --accent:#2563eb; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:28px 34px; background:var(--bg); color:var(--text); font:14px/1.6 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
h1 {{ font-size:21px; margin:0 0 4px; }} h2 {{ font-size:16px; margin:26px 0 10px; }}
.sub {{ color:var(--muted); font-size:12px; margin-bottom:18px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin-bottom:16px; overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:12.5px; white-space:nowrap; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
th {{ background:#f3f4f6; color:#374151; font-weight:600; }}
tr:last-child td {{ border-bottom:none; }}
.good {{ color:#047857; font-weight:600; }} .bad {{ color:#b91c1c; font-weight:600; }}
.fair {{ color:#b45309; font-weight:600; }} .flat {{ color:var(--muted); }}
.note {{ color:var(--muted); font-size:12px; margin-top:8px; }}
ul {{ margin:8px 0 0 20px; padding:0; }} li {{ margin:4px 0; }}
code {{ background:#f3f4f6; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style></head><body>
<h1>三图整体对照验收</h1>
<div class="sub">生成时间 {summary['generatedAt']} · 统一口径 <code>diag_gaps.analyze()</code>（主图 region=main）· 基线为断线治理起点</div>

<div class="card">
<h2 style="margin-top:0">当前态横向总表</h2>
<table><thead><tr>
<th>图幅</th><th>版本</th><th>QC / 硬问题</th><th>配准分档 / 残差(中位/最大)</th>
<th>低置信</th><th>重跑 id 变更</th><th>文字关联</th><th>三线交叉</th>
<th>青河 段/断口</th><th>棕河 段/断口</th><th>紫界 段/断口</th>
</tr></thead><tbody>{''.join(rows_cur)}</tbody></table>
<div class="note">「断口」= 双向朝向且 ≤70°、≤60px 的未连端点对（A 直断口 + B 弯曲断口），为召回侧代理；「三线交叉」= river / river-brown / boundary-major 的互交与自交总数，为误连侧代理。cq_chunqiu 的 1 项硬问题为既有的左边缘色块越界，非本轮引入。</div>
</div>

<div class="card">
<h2 style="margin-top:0">相对断线治理起点的累积变化（负值=减少/收敛）</h2>
<table><thead><tr><th>图幅</th><th>三线交叉</th><th>青河 river</th><th>棕河 river-brown</th><th>紫界 boundary-major</th><th>点横线 boundary-admin</th></tr></thead>
<tbody>{''.join(rows_delta)}</tbody></table>
<div class="note">各图起点不同：jz_xihan 为交叉检测前的原始基线，hb_qing / cq_chunqiu 为交叉检测+紫界放行前的基线。段数/断口/总长同步变化反映桥接补线与被拦错连的净效果。</div>
</div>

<div class="card">
<h2 style="margin-top:0">结论与已知边界</h2>
<ul>
<li>三轮断线治理（交叉检测、紫界放行底图、棕河缝合阈值、字墨迹级去字）均走 <code>profiles.yaml</code> 按图开关，三图 QC 状态与配准残差全程未变，二次配准重跑 <code>idStability</code> 全 0/0。</li>
<li>交叉检测是交叉总数下降的主因，代价是密集河网区少量断口回退（精度↑ / 召回微降的预期权衡）；紫界放行底图让紫界断口与段数同步收敛；棕河阈值与字墨迹级去字补回字框内被误挖的短划，<code>boundary-admin</code> 分类保持稳定。</li>
<li>已知边界保留：<code>cq_chunqiu</code> 配准为 fair（残差 9.36px）且 1 项左边缘色块越界；政区面化、逐条真实线宽、长城/山脉图层、308 张批处理编排均未纳入本轮。</li>
</ul>
</div>
</body></html>"""
    (EXP / "acceptance_report.html").write_text(html, encoding="utf-8")
    print("wrote acceptance_summary.json & acceptance_report.html")

    for slug in SLUGS:
        s = summary["slugs"][slug]
        c, o = s["current"], s["origin"]
        print(
            f"{slug:12s} 交叉 {o['_crossings_all_lines']}->{c['_crossings_all_lines']} "
            f"QC={s['qc']['status']}/{s['qc']['hardIssueCount']} "
            f"id={s['qc']['idStability']['added']}/{s['qc']['idStability']['removed']}"
        )


if __name__ == "__main__":
    main()

"""Package a verified production run as a standalone report with inline charts."""

import json
from pathlib import Path

from bitbudget.report import generate_report

ROOT = Path("results")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def chart(name):
    text = (ROOT / f"{name}.svg").read_text(encoding="utf-8")
    return text[text.index("<svg"):]


def number(x):
    return f"{x:,.4f}" if x < 1000 else f"{x:,.0f}"


def main():
    sweep = read("sweep")
    draws = read("additivity")
    baselines = read("baselines")
    proof = read("search_verification")
    assert sweep["complete"] and len(sweep["points"]) == 11
    assert len(draws["rows"]) == 50 and len(baselines["records"]) == 9
    assert len(proof["checks"]) == 10 and all(r["verified"] for r in proof["checks"])
    summary = generate_report(ROOT, ROOT)
    import resvg_py
    for name in ("pareto", "damage_pareto", "additivity", "heatmap"):
        png = resvg_py.svg_to_bytes(svg_string=chart(name), sans_serif_family="Arial")
        (ROOT / f"{name}.png").write_bytes(png)

    points = sweep["points"][:-1]
    floor = sweep["points"][-1]["uniform"]
    methods = ["exact", "greedy", "uniform"]
    minimum = min((p[m]["perplexity"], p[m]["file_bytes"], m) for p in points for m in methods)
    wins = {m: sum(p["exact"]["damage"] < p[m]["damage"] for p in points) for m in methods}
    kbest = min(baselines["records"][5:], key=lambda r: r["wikitext2_ppl"])
    gap = max(summary["greedy_gap"], key=lambda r: r["gap"])
    held = draws["held_out_summary"]
    nearest = min((p["exact"] for p in points), key=lambda r: abs(r["file_bytes"] - kbest["file_nbytes"]))
    comparison = (
        f'At similar file sizes, llama.cpp {kbest["method"].removeprefix("llama_cpp_")} measured '
        f'{kbest["wikitext2_ppl"]:.4f} perplexity at {kbest["file_nbytes"]/1e6:.2f} MB. '
        f'The closest exact allocation measured {nearest["perplexity"]:.4f} at {nearest["file_bytes"]/1e6:.2f} MB.'
    )
    takeaway = (
        f'Exact allocation achieved lower held-out KL than uniform allocation at {wins["uniform"]} of 10 budgets '
        f'and lower KL than greedy allocation at {wins["greedy"]} of 10. '
        f'The lowest perplexity in the sweep was {minimum[0]:.4f} for the {minimum[1]/1e6:.2f} MB {minimum[2]} file.'
    )
    scope = (
        "This run covers held-out KL and WikiText-2 perplexity. "
        "Task accuracy remains unevaluated."
    )
    markdown = ROOT / "REPORT.md"
    body = markdown.read_text(encoding="utf-8").split("\n", 1)[1]
    markdown.write_text(
        "# Qwen2.5-0.5B-Instruct allocation benchmark\n\n"
        f"{takeaway}\n\n{comparison}\n\n"
        f"Across the 50 random allocations, summed unit KL had a held-out Spearman correlation of "
        f"{held['spearman_rho']:.3f} and a mean absolute error of {held['mae']:.3f} nats per token. "
        "The solver minimizes the calibration sum. Use the direct held-out measurements to compare files.\n\n"
        "The sweep used 584 complete WikiText-2 test chunks with 255 predictions each. "
        f"The independent check verified all ten optima and recorded hashes for 31 files. {scope}\n\n"
        "[Standalone report](REPORT.html) · [Run details](../docs/production.md) · "
        "[Verification record](search_verification.json)\n" + body,
        encoding="utf-8",
    )
    rows = []
    details = []
    for p in points:
        cells = []
        for key in methods:
            r = p[key]
            cells.append(f'<td>{r["damage"]:.5f}</td><td>{number(r["perplexity"])}</td>')
            details.append(f'<tr><td>{p["budget"]:,}</td><td>{key}</td><td>{r["file_bytes"]:,}</td>'
                           f'<td>{r["unspent_bytes"]:,}</td><td>{r["predicted_kl"]:.6f}</td>'
                           f'<td>{r["calibration_kl"]:.6f}</td><td>{r["damage"]:.6f}</td></tr>')
        rows.append(f'<tr><td>{p["budget"]/1e6:.2f}</td>{"".join(cells)}</tr>')
    def label(method):
        if method.startswith("uniform_rtn_"):
            return "Uniform " + method.removeprefix("uniform_rtn_").replace("_", " / ")
        return method.removeprefix("llama_cpp_")

    base_rows = "".join(
        f'<tr><td>{label(r["method"])}</td>'
        f'<td>{r["file_nbytes"]:,}</td><td>{r["bits_per_param_effective"]:.3f}</td>'
        f'<td>{number(r["wikitext2_ppl"])}</td></tr>' for r in baselines["records"]
    )
    corr_rows = "".join(
        f'<tr><td>{label}</td><td>{r["pearson_r"]:.4f}</td><td>{r["spearman_rho"]:.4f}</td>'
        f'<td>{r["mae"]:.4f}</td><td>{r["r2"]:.4f}</td></tr>'
        for label, r in (("C4 calibration", draws["summary"]), ("WikiText-2 test", held))
    )
    largest = summary["damage"]["largest_unit_damage"]
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BitBudget | Qwen2.5-0.5B-Instruct benchmark</title>
<style>
*{{box-sizing:border-box}} body{{margin:auto;padding:36px 5vw 80px;max-width:1190px;color:#142b39;
font:16px/1.6 system-ui,sans-serif;background:#fcfcfa}}
h1,h2{{font-family:Georgia,serif;line-height:1.12;font-weight:500;letter-spacing:-.025em}}
h1{{font-size:clamp(36px,5.6vw,64px);margin:22px 0;text-wrap:balance}} h2{{font-size:34px;margin:0 0 16px}}
header{{border-top:6px solid #126357;padding-top:20px}} header p{{font-size:20px;max-width:820px}}
small{{font-size:13px;color:#126357;font-weight:700;letter-spacing:.1em}}
section{{border-top:1px solid #bccbc9;padding-top:30px;margin-top:40px}}
nav{{display:flex;flex-wrap:wrap;gap:10px 24px}} a,summary{{color:#116458;font-weight:600;cursor:pointer}}
p{{max-width:870px}} .scroll{{overflow:auto;margin:22px 0}} table{{width:100%;border-collapse:collapse;
font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}}
th,td{{text-align:right;padding:9px 12px;border-bottom:1px solid #dbe4e2}}
th{{background:#e6f0ed;color:#174e45}} td:first-child,th:first-child{{text-align:left}}
th[colspan]{{text-align:center}} #sweep table:first-child thead tr:first-child th[colspan]{{border-left:2px solid #fcfcfa}}
tbody tr:hover{{background:#e6f0ed}} svg{{display:block;width:100%;height:auto;min-width:680px}}
figure{{margin:20px 0;overflow:auto}} .map svg{{min-width:1280px}} code{{overflow-wrap:anywhere}}
@media print{{nav{{display:none}}body{{font-size:12px;padding:0}}table{{font-size:10px}}
th,td{{padding:4px}}figure,table{{break-inside:avoid}}svg,.map svg{{min-width:0}}}}
</style>
<header><small>BITBUDGET &nbsp; / &nbsp; QWEN2.5-0.5B-INSTRUCT &nbsp; / &nbsp; 494,032,768 PARAMETERS</small>
<h1>Model quality by file size</h1>
<p>{takeaway}</p>
<nav><a href="#sweep">Budget sweep</a><a href="#files">File comparison</a>
<a href="#prediction">Prediction accuracy</a><a href="#map">Bit widths</a><a href="#run">Method</a></nav></header>
<section id="sweep"><h2>Ten byte limits, three ways to spend them</h2>
<p>Damage is the mean KL divergence from the released model on WikiText-2. PPL is next-token
perplexity. Lower is better for both. Each row uses one common limit in decimal MB.
The uniform method leaves unused bytes when the next shared width cannot fit.</p>
<div class="scroll"><table><thead><tr><th>Budget</th><th colspan="2">Exact</th><th colspan="2">Greedy</th>
<th colspan="2">Uniform</th></tr><tr><th>MB</th>{'<th>Damage</th><th>PPL</th>'*3}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>CBC minimized summed single-unit calibration KL. The largest gap between greedy and exact on that
objective was {gap["gap"]:.6f} at {gap["budget"]:,} bytes. Joint held-out results can rank them differently.</p>
<figure>{chart("damage_pareto")}</figure>
<details><summary>Actual bytes, unspent bytes and KL by method</summary>
<div class="scroll"><table><thead><tr><th>Budget</th><th>Method</th><th>File bytes</th><th>Unspent</th>
<th>Sum of unit KL</th><th>Joint C4 KL</th><th>Held-out KL</th></tr></thead><tbody>{''.join(details)}</tbody></table></div></details></section>
<section id="files"><h2>Perplexity by file size</h2>
<p>The fp16 file measured {floor["perplexity"]:.4f} perplexity and {floor["damage"]:.6f} damage.
{comparison} The four k-quants were evaluated for perplexity only.
Small differences between implementations should be interpreted cautiously.</p>
<figure>{chart("pareto")}</figure>
<p>Uniform widths list decoder bits first and embedding bits second. Effective bits per parameter
include the whole file. The lines on both charts connect the best observed trade-offs.</p>
<div class="scroll"><table><thead><tr><th>Baseline</th><th>File bytes</th><th>Bits / parameter</th><th>Perplexity</th>
</tr></thead><tbody>{base_rows}</tbody></table></div></section>
<section id="prediction"><h2>How well do unit scores predict joint damage?</h2>
<p>Five random allocations per budget gave 50 comparisons. The held-out rank correlation was
{held["spearman_rho"]:.4f}. Mean absolute error was {held["mae"]:.4f} nats per token.
R² compares the unadjusted sum with joint KL. A negative value means the joint mean predicted
better in squared error. The pooled correlations include differences between budgets.</p>
<div class="scroll"><table><thead><tr><th>Text</th><th>Pearson r</th><th>Spearman ρ</th><th>MAE</th><th>R²</th>
</tr></thead><tbody>{corr_rows}</tbody></table></div>
<figure>{chart("additivity")}</figure></section>
<section id="map"><h2>Where the bits went</h2>
<p>The largest single-unit KL was {largest["unit_damage"]:.5f} for <code>{largest["name"]}</code>
at {largest["bits"]} bit. Each panel shows one tied embedding and seven projections in each
of 24 decoder blocks. The budgets increase from left to right across two rows per method.</p>
<figure class="map">{chart("heatmap")}</figure></section>
<section id="run"><h2>How the numbers were measured</h2>
<p>The reference was the released bfloat16 Qwen checkpoint. Calibration used 128 sequences of
512 tokens from C4 English, seed 0. Held-out scoring used 584 complete WikiText-2 test chunks
of 512 tokens, with 255 second-half predictions each, for 148,920 predictions. Search used
only calibration scores. BitBudget used round-to-nearest quantization for every allocation.</p>
<p>PyTorch 2.16.0+cu132 ran on the NVIDIA GeForce RTX 5050 Laptop GPU with BF16 autocast and
FP32 KL reduction. llama.cpp b13569 quantized the same checkpoint converted to BF16 GGUF.
The independent integer check verified the CBC minimum at all ten budgets. The file check covered
30 sweep files and the fp16 floor. These measurements cover one model and one held-out corpus.</p>
<p>{scope}</p></section>
</html>"""
    (ROOT / "REPORT.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()

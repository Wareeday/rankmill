"""Standalone report. All data stays in the output directory."""

from html import escape
import os
import secrets
import stat


def _open_temp(directory, name):
    for _ in range(100):
        temp = directory / f".{name}.{secrets.token_hex(8)}.tmp"
        try:
            return os.open(temp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666), temp
        except FileExistsError:
            continue
    raise FileExistsError(f"{directory}: could not create a temporary file for {name}")


def _write_atomic_preserving_symlink(save_path, page):
    target = save_path.resolve() if save_path.is_symlink() else save_path
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    fd, temp = _open_temp(target.parent, target.name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if mode is not None:
                os.chmod(temp, mode)
            stream.write(page)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def render(out, run, summary, rows, queries, *, redact_queries=False):
    def row_html(index, row):
        delta = row["selected"] - row["baseline"]
        kind = "win" if delta > 0 else "loss" if delta < 0 else "tie"
        query = f"Query #{index}" if redact_queries else escape(queries[row["id"]]["text"])
        return f"""<tr class="{kind}" data-order="{index}" data-delta="{delta:.12f}"><td dir="auto">{query}</td><td>{row["baseline"]:.3f}</td><td>{row["selected"]:.3f}</td><td>{delta:+.3f}</td></tr>"""

    count = summary["queries"]
    low, high = summary["interval"]
    ordered = sorted(rows, key=lambda r: r["selected"] - r["baseline"])
    cards = "".join(
        f"<article>{label}<b>{summary[key]['ndcg']:.4f}</b>Recall@10 &nbsp; {summary[key]['recall']:.4f}</article>"
        for key, label in [("baseline", "BM25"), ("selected", "Selected recipe")]
    )
    if redact_queries:
        settings = "Scorer settings and source are hidden."
    else:
        settings = " · ".join(
            f"{escape(name)} {escape(str(value))}" for name, value in run["best"].items()
        )
        if "source" in run:
            settings += (
                "<details><summary>Winning Python scorer</summary>"
                '<pre tabindex="0" role="region" aria-label="Winning Python scorer source">'
                + escape(run["source"])
                + "</pre></details>"
            )
    header_meta = (
        "Redacted run · Seed [redacted]"
        if redact_queries
        else f'{len(run["trials"])} trials · Seed {escape(str(run["seed"]))}'
    )
    trials = "".join(
        f"<tr><td>{'[redacted]' if redact_queries else escape(str(r['trial']))} &nbsp; {'kept' if r['kept'] else ''}</td><td>{r['ndcg']:.5f}</td><td>{r['recall']:.5f}</td><td>{r['seconds']:.2f}s</td></tr>"
        for r in run["trials"]
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rankmill · Evaluation</title>
<style>
*{{box-sizing:border-box}}body{{max-width:1080px;margin:auto;padding:4vw;background:#f6f7fa;color:#172338;font:16px/1.55 system-ui}}
header,section{{display:flex;gap:14px;flex-wrap:wrap;justify-content:space-between}}
header{{border-bottom:1px solid #c4ccd7;padding-bottom:20px}}h1{{letter-spacing:-.04em;font-size:clamp(28px,5vw,48px);margin-bottom:10px}}
article{{background:white;flex:1 1 210px;border:1px solid #dde3ed;border-radius:14px;padding:20px}}article:last-child{{background:#142f54;color:white}}b{{display:block;font-size:38px;letter-spacing:-1px}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:12px 6px;border-bottom:1px solid #d7dfea;text-align:right}}td:first-child,th:first-child{{text-align:left;overflow-wrap:anywhere}}
.win td:last-child{{color:#00734a}}.loss td:last-child{{color:#b43319}}summary,select,button{{cursor:pointer}}summary{{font-weight:bold}}details{{padding:16px 0;border-block:1px solid #c4ccd7}}select,input,button{{font:inherit;max-width:100%;padding:8px;border:1px solid #cad2dc;border-radius:7px}}button{{background:white;color:inherit}}pre{{max-width:100%;overflow:auto;tab-size:4}}button:focus-visible,pre:focus-visible{{outline:2px solid #142f54;outline-offset:2px}}@media(max-width:550px){{td,th{{font-size:12px;padding:8px 3px}}pre{{font-size:12px}}}}.visually-hidden{{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}}
@media screen{{.dark{{color-scheme:dark}}.dark body{{background:#12161d;color:#e3e8ef}}.dark header,.dark details{{border-color:#3b4757}}.dark article,.dark select,.dark input,.dark button{{border-color:#4a586b}}.dark article:not(:last-child),.dark select,.dark input,.dark button{{background:#1c232e;color:inherit}}.dark td,.dark th{{border-color:#2f3a49}}.dark .win td:last-child{{color:#4cc38a}}.dark .loss td:last-child{{color:#ff8f73}}.dark button:focus-visible,.dark pre:focus-visible{{outline-color:#8fb8ff}}}}@media print{{#dark-mode{{display:none}}}}
</style>
<header><strong>Rankmill</strong><span>{header_meta}</span><button id="dark-mode" type="button" aria-pressed="false">Dark mode</button></header>
<h1>Held-out nDCG@10</h1>
<section>{cards}<article>Mean change<b>{summary["delta"]:+.4f}</b>95% paired interval [{low:+.4f}, {high:+.4f}]</article></section>
<p>{settings}</p>
<details><summary>Training history</summary><table><caption class="visually-hidden">Training history</caption><thead><tr><th scope="col">Trial</th><th scope="col">nDCG@10</th><th scope="col">Recall@10</th><th scope="col">Scoring</th></tr></thead><tbody>{trials}</tbody></table></details>
<h2>Query changes</h2>
<section>
 <select id="result-filter" aria-label="Result filter"><option value="">All ({count})</option><option value="loss">Worse ({summary["losses"]})</option><option value="win">Better ({summary["wins"]})</option><option value="tie">Tied ({count - summary["wins"] - summary["losses"]})</option></select>
 <select id="sort-order" aria-label="Sort order"><option value="default">Default order</option><option value="delta-asc">Change: low to high</option><option value="delta-desc">Change: high to low</option></select>
 <input id="query-search" type="search" placeholder="Find a query" aria-label="Find a query">
 <button id="reset-filters" type="button">Reset filters</button>
</section>
<table><caption class="visually-hidden">Query changes</caption><thead><tr><th scope="col">Query</th><th scope="col">BM25</th><th scope="col">Selected</th><th scope="col">Change</th></tr></thead><tbody id="queries">{"".join(row_html(i, row) for i, row in enumerate(ordered, 1))}</tbody></table>
<p id="no-matches" role="status" hidden>No queries match the current filters.</p>
<script>
const darkMode=document.querySelector("#dark-mode")
function setDark(on){{
 document.documentElement.classList.toggle("dark", on)
 darkMode.setAttribute("aria-pressed", String(on))
}}
// Some browsers refuse storage for local files. The button still works there.
try{{ setDark(localStorage.getItem("rankmill-dark")==="1") }}catch{{}}
darkMode.addEventListener("click",()=>{{
 const on=darkMode.getAttribute("aria-pressed")!=="true"
 setDark(on)
 try{{ localStorage.setItem("rankmill-dark", on ? "1" : "0") }}catch{{}}
}})
const resultFilter=document.querySelector("#result-filter")
const sortOrder=document.querySelector("#sort-order")
const querySearch=document.querySelector("#query-search")
const tbody=document.querySelector("#queries")
function applySort(){{
 const mode=sortOrder.value
 const rows=Array.from(tbody.querySelectorAll("tr"))
 rows.sort((a,b)=>{{
  const oa=Number(a.dataset.order), ob=Number(b.dataset.order)
  if(mode==="default") return oa-ob
  const da=Number(a.dataset.delta), db=Number(b.dataset.delta)
  if(da!==db) return mode==="delta-desc" ? db-da : da-db
  return oa-ob
 }})
 for(const row of rows) tbody.appendChild(row)
}}
function caseFold(value){{
 return value.normalize("NFC").toLowerCase().replace(/ß/g,"ss").replace(/ς/g,"σ").replace(/\u0307/g,"")
}}
function applyFilters(){{
 const filter=resultFilter.value
 const term=caseFold(querySearch.value)
 let visible=0
 for(const row of document.querySelectorAll("#queries tr")){{
 row.hidden=Boolean(filter && row.className!==filter) || !caseFold(row.cells[0].textContent).includes(term)
 if(!row.hidden) visible++
 }}
 document.querySelector("#no-matches").hidden=visible>0 || !(filter || term)
}}
resultFilter.addEventListener("change", applyFilters)
sortOrder.addEventListener("change", ()=>{{ applySort(); applyFilters() }})
querySearch.addEventListener("input", applyFilters)
document.querySelector("#reset-filters").addEventListener("click",()=>{{
 resultFilter.value=""
 sortOrder.value="default"
 querySearch.value=""
 applySort()
 applyFilters()
}})
</script></html>"""
    save_path = out / "report.html"
    _write_atomic_preserving_symlink(save_path, page)
    print(save_path)

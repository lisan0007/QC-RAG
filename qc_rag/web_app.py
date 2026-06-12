import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict
from urllib.parse import urlparse

from .annotator import LearningAnnotator
from .schema import LABEL_COLUMNS, OUTPUT_COLUMNS

HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>QC-RAG Social Annotation</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg:        #F9F8F6;
      --surface:   #FFFFFF;
      --surface-2: #F1EFEA;
      --border:    #E2DDD5;
      --ink:       #110F0D;
      --ink-2:     #524A40;
      --ink-3:     #8E8270;
      --accent:    #E05E2E;
      --accent-2:  #C7481B;
      --good:      #16A34A;
      --bad:       #DC2626;
      --shadow-sm: 0 1px 3px rgba(17,15,13,.05), 0 1px 2px rgba(17,15,13,.03);
      --radius:    12px;
      --radius-sm: 8px;
    }
    [data-theme="dark"] {
      --bg:        #0E0C0A;
      --surface:   #1A1715;
      --surface-2: #27221F;
      --border:    #352E2B;
      --ink:       #F7F5F2;
      --ink-2:     #B5A99B;
      --ink-3:     #807466;
      --accent:    #F47C4D;
      --accent-2:  #E05E2E;
      --good:      #22C55E;
      --bad:       #EF4444;
      --shadow-sm: 0 1px 3px rgba(0,0,0,.3);
    }
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh;
      background: var(--bg); color: var(--ink);
      font: 14px/1.6 Inter, -apple-system, sans-serif;
    }
    .shell { width: min(1180px, calc(100% - 40px)); margin: 32px auto; }

    header {
      display: flex; align-items: center; justify-content: space-between;
      gap: 16px; margin-bottom: 28px; padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
    }
    .wordmark { display: flex; align-items: center; gap: 10px; }
    .wordmark-icon {
      width: 32px; height: 32px; border-radius: 8px;
      background: var(--accent); display: grid; place-items: center;
    }
    h1 { margin: 0; font: 500 18px/1.1 Inter, sans-serif; letter-spacing: -.01em; }
    .sub { margin: 2px 0 0; font-size: 13px; color: var(--ink-2); }
    .top-actions { display: flex; align-items: center; gap: 12px; }

    .status {
      display: flex; align-items: center; gap: 7px;
      font-size: 12px; color: var(--ink-2);
      background: var(--surface-2); border: 1px solid var(--border);
      border-radius: 999px; padding: 5px 12px;
    }
    .dot { width: 7px; height: 7px; border-radius: 999px; background: var(--good); flex-shrink: 0; }

    button, select, input, textarea { font: inherit; }
    button {
      cursor: pointer; border: 1px solid var(--border); border-radius: var(--radius-sm);
      padding: 8px 14px; font-size: 13px; font-weight: 500;
      background: var(--surface); color: var(--ink);
      transition: background .14s, border-color .14s, color .14s; white-space: nowrap;
    }
    button:hover { background: var(--surface-2); border-color: var(--ink-3); }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button.primary:hover { background: var(--accent-2); border-color: var(--accent-2); }
    button.good { background: var(--good); border-color: var(--good); color: #fff; }
    button.good:hover { filter: brightness(1.1); }
    button.bad  { background: var(--bad);  border-color: var(--bad);  color: #fff; }
    button.bad:hover  { filter: brightness(1.1); }
    button.ghost { background: transparent; border-color: var(--border); color: var(--ink-2); font-size: 12px; padding: 6px 12px; }
    button.ghost:hover { color: var(--ink); border-color: var(--ink-3); background: var(--surface-2); }
    #themeBtn { font-size: 16px; padding: 6px 8px; line-height: 1; border-radius: 8px; }

    .grid { display: grid; grid-template-columns: minmax(0,1.1fr) minmax(340px,.9fr); gap: 16px; }

    .panel {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); box-shadow: var(--shadow-sm); padding: 20px 22px;
    }
    .panel-title {
      font-size: 11px; font-weight: 600; text-transform: uppercase;
      letter-spacing: .07em; color: var(--ink-3); margin: 0 0 16px;
    }
    .panel.wide { margin-top: 16px; }

    label { display: block; font-size: 12px; font-weight: 500; color: var(--ink-2); margin: 16px 0 6px; }
    textarea, input, select {
      width: 100%; background: var(--bg); border: 1px solid var(--border);
      border-radius: var(--radius-sm); color: var(--ink); padding: 10px 12px;
      outline: none; transition: border-color .14s, box-shadow .14s;
    }
    textarea:focus, input:focus, select:focus {
      border-color: var(--accent); box-shadow: 0 0 0 3px rgba(224,94,46,.12);
    }
    textarea { min-height: 120px; resize: vertical; }
    select { cursor: pointer; }

    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0 4px; }
    .chip {
      font-size: 11px; font-weight: 500; padding: 4px 10px; border-radius: 999px;
      background: var(--surface-2); border: 1px solid var(--border); color: var(--ink-2);
      cursor: pointer; transition: background .12s, color .12s, border-color .12s;
      white-space: nowrap; max-width: 180px; overflow: hidden; text-overflow: ellipsis;
    }
    .chip:hover { background: var(--accent); border-color: var(--accent); color: #fff; }

    .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 16px; }
    .progress-bar { display: none; height: 3px; background: var(--surface-2); border-radius: 999px; overflow: hidden; margin-top: 16px; }
    .progress-bar.active { display: block; }
    .progress-fill { height: 100%; width: 35%; background: var(--accent); border-radius: 999px; animation: progress-slide 1s infinite linear; }
    @keyframes progress-slide {
      0% { transform: translateX(-100%); }
      100% { transform: translateX(300%); }
    }
    .error { min-height: 18px; font-size: 12px; color: var(--bad); margin-top: 8px; font-weight: 500; }

    .result-grid { display: grid; grid-template-columns: 120px 1fr; gap: 6px 12px; }
    .rkey {
      font-size: 11px; font-weight: 600; text-transform: uppercase;
      letter-spacing: .05em; color: var(--ink-3); padding: 8px 0;
      display: flex; align-items: center;
    }
    .rval {
      font-size: 13px; padding: 7px 10px; border-radius: 6px;
      background: var(--surface-2); overflow-wrap: anywhere;
      color: var(--ink); border: 1px solid transparent;
    }
    .rval.keyword-val {
      color: var(--accent); font-weight: 600;
      border-color: rgba(224,94,46,.2); background: rgba(224,94,46,.06);
    }

    .meta { margin-top: 14px; font-size: 11px; color: var(--ink-3); line-height: 1.9; }
    .badge {
      display: inline-block; font-size: 10px; font-weight: 600;
      text-transform: uppercase; letter-spacing: .04em; padding: 2px 7px;
      border-radius: 999px; background: var(--surface-2);
      border: 1px solid var(--border); color: var(--ink-2);
      vertical-align: middle; margin-right: 8px;
    }

    .divider { border: none; border-top: 1px solid var(--border); margin: 18px 0; }
    .correction { display: none; }
    .correction.open { display: block; }
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

    pre {
      margin: 16px 0 0; max-height: 220px; overflow: auto;
      background: var(--surface-2); border: 1px solid var(--border); color: var(--ink-2);
      border-radius: var(--radius-sm); padding: 12px 14px;
      font: 11px/1.6 "SF Mono","Fira Code",monospace; white-space: pre-wrap;
    }

    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th {
      text-align: left; padding: 8px 10px; font-size: 10px; font-weight: 600;
      text-transform: uppercase; letter-spacing: .06em; color: var(--ink-3);
      border-bottom: 1px solid var(--border);
    }
    td {
      text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border);
      color: var(--ink); vertical-align: top; line-height: 1.5;
    }
    tr.data-row { cursor: pointer; }
    tr.data-row:hover td { background: var(--surface-2); }
    tr:last-child td { border-bottom: none; }

    @media (max-width: 860px) {
      .grid { grid-template-columns: 1fr; }
      header { flex-direction: column; align-items: flex-start; }
      .form-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<div class="shell">

  <header>
    <div class="wordmark">
      <div class="wordmark-icon">
        <svg width="18" height="18" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M24 6C14.06 6 6 14.06 6 24s8.06 18 18 18 18-8.06 18-18S33.94 6 24 6zm0 6a3 3 0 1 1 0 6 3 3 0 0 1 0-6zm-2 10h4v14h-4V22z" fill="white"/>
        </svg>
      </div>
      <div>
        <h1>QC-RAG Annotation</h1>
        <div class="sub">RAG · NVIDIA NIM · Online learning · Human correction</div>
      </div>
    </div>
    <div class="top-actions">
      <div class="status"><span class="dot"></span><span id="mode">Loading…</span></div>
      <button id="themeBtn" title="Toggle theme">☀︎</button>
    </div>
  </header>

  <div class="grid">
    <section class="panel">
      <p class="panel-title">Analyze Comment</p>
      <label for="postText">Post text</label>
      <textarea id="postText">বিশ্বকাপের খেলা দেখতে দেখতে হয়ে যাক Mr. Noodles ব্রেক!#MrNoodles #FIFA #WorldCup #WC2026 #AmazingTaste #EnjoyTheBest See less</textarea>
      <label for="comment">Comment</label>
      <textarea id="comment" style="min-height:80px">এখন উপভোগ করছি</textarea>
      <div class="chips" id="chips"></div>
      <div class="actions">
        <button class="primary" id="analyzeBtn">Analyze →</button>
        <button class="ghost" id="clearBtn">Clear</button>
      </div>
      <div class="progress-bar" id="progressBar">
        <div class="progress-fill"></div>
      </div>
      <div class="error" id="error"></div>
    </section>

    <section class="panel">
      <p class="panel-title">Annotation</p>
      <div class="result-grid" id="resultGrid"></div>
      <div class="meta" id="meta"></div>
      <div class="actions">
        <button class="good" id="acceptBtn">✓ Accept &amp; Learn</button>
        <button class="bad"  id="rejectBtn">✗ Reject &amp; Correct</button>
      </div>
      <div class="correction" id="correction">
        <hr class="divider">
        <p class="panel-title">Correction</p>
        <div class="form-grid" id="correctionFields"></div>
        <label for="keywordInput">Keyword</label>
        <input id="keywordInput" maxlength="80">
        <label for="teachingNoteInput">Teaching note <span style="font-weight:400;color:var(--ink-3)">(optional)</span></label>
        <textarea id="teachingNoteInput" style="min-height:72px" placeholder="e.g. comment compares Davidoff, so target brand should be Davidoff."></textarea>
        <div class="actions">
          <button class="primary" id="submitCorrectionBtn">Submit &amp; Learn</button>
        </div>
      </div>
      <pre id="raw">{}</pre>
    </section>
  </div>

  <section class="panel wide">
    <p class="panel-title">Recently Learned RAG Entries</p>
    <table>
      <thead><tr><th>Brand</th><th>Sentiment</th><th>Category</th><th>Comment</th><th>Reason</th></tr></thead>
      <tbody id="learnedRows"></tbody>
    </table>
  </section>

</div>
<script>
const labelFields  = ["subBrandName","sentiment","category","subCategory","emotion","profileTag"];
const outputFields = ["subBrandName","sentiment","category","subCategory","emotion","profileTag","keyword"];
let taxonomy = {};
let current  = null;
const presets = [
  ["বিশ্বকাপের খেলা দেখতে দেখতে হয়ে যাক Mr. Noodles ব্রেক!#MrNoodles #AmazingTaste", "এখন উপভোগ করছি"],
  ["ম্যাগি নুডলস ছোটবেলার কথা মনে করিয়ে দেয়", "আমিও ছোটবেলা থেকে খাই"],
  ["Nescafe Hazelnut is perfect for midnight coffee", "I did not like the taste"],
  ["কনটেস্টে জিতে নিন পুরস্কার", "অসংখ্য ধন্যবাদ এবং অভিনন্দন"],
  ["MAGGI recipe idea", "সাপোর্ট করেন এবং ফলো করেন"]
];
function $(id){ return document.getElementById(id); }
function setTheme(t){
  document.documentElement.dataset.theme = t;
  localStorage.setItem('theme', t);
  $('themeBtn').textContent = t === 'dark' ? '☾' : '☀︎';
}
setTheme(localStorage.getItem('theme') || 'light');
$('themeBtn').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

function renderResult(row){
  $('resultGrid').innerHTML = outputFields.map(f => {
    const isKw = f === 'keyword';
    return `<div class="rkey">${f}</div><div class="rval${isKw?' keyword-val':''}" id="v-${f}">${row?.[f]||'—'}</div>`;
  }).join('');
}
function fillCorrection(row){
  $('correctionFields').innerHTML = labelFields.map(f =>
    `<div><label>${f}</label><select id="c-${f}">${(taxonomy[f]||[]).map(v=>`<option${v===row[f]?' selected':''}>${v}</option>`).join('')}</select></div>`
  ).join('');
  $('keywordInput').value = row.keyword || '';
  if($('teachingNoteInput')) $('teachingNoteInput').value = '';
}
function renderLearned(rows){
  $('learnedRows').innerHTML = (rows||[]).map((r,i)=>
    `<tr class="data-row" data-i="${i}"><td>${r.subBrandName||''}</td><td>${r.sentiment||''}</td><td>${r.category||''}</td><td>${r.comment||''}</td><td>${r.reason||''}</td></tr>`
  ).join('') || '<tr><td colspan="5" style="color:var(--ink-3);text-align:center;padding:20px">No learned entries yet.</td></tr>';
  [...document.querySelectorAll('#learnedRows tr[data-i]')].forEach(tr=>tr.onclick=()=>{
    const r=rows[Number(tr.dataset.i)]; $('postText').value=r.postText||''; $('comment').value=r.comment||'';
  });
}
function renderMeta(data){
  $('meta').innerHTML =
    `<span class="badge">${data.source||'—'}</span>` +
    `confidence <strong>${Number(data.confidence||0).toFixed(3)}</strong>` +
    ` &nbsp; learned <strong>${data.learned?'yes':'no'}</strong>`;
}
async function health(){
  const res=await fetch('/api/health'); const data=await res.json();
  taxonomy=data.taxonomy;
  const learned = data.learned_count > 0 ? ` · ★ ${data.learned_count} learned` : '';
  $('mode').textContent=`${data.rows} rows${learned} · ${data.mode}`;
  renderLearned(data.recent);
  $('chips').innerHTML=presets.map((p,i)=>`<button class="chip" data-i="${i}">${p[1]}</button>`).join('');
  [...document.querySelectorAll('.chip')].forEach(ch=>ch.onclick=()=>{
    const p=presets[Number(ch.dataset.i)]; $('postText').value=p[0]; $('comment').value=p[1];
  });
}
async function analyze(learn=false){
  $('error').textContent=''; $('analyzeBtn').disabled=true; $('analyzeBtn').textContent='Analyzing…';
  $('progressBar').classList.add('active');
  try{
    const res=await fetch('/api/annotate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({postText:$('postText').value,comment:$('comment').value,learn})});
    const data=await res.json(); if(!res.ok) throw new Error(data.error||'Failed');
    current=data; renderResult(data.row); fillCorrection(data.row); renderMeta(data);
    $('raw').textContent=JSON.stringify(data,null,2); $('correction').classList.remove('open');
    await health();
  } catch(e){ $('error').textContent=e.message; } finally {
    $('analyzeBtn').disabled=false; $('analyzeBtn').textContent='Analyze →';
    $('progressBar').classList.remove('active');
  }
}
$('analyzeBtn').onclick = () => analyze(false);
$('acceptBtn').onclick = async () => {
  if(!current) return;
  await fetch('/api/accept',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...current.row, source: current.source})});
  await health(); $('meta').innerHTML='<span style="color:var(--good);font-weight:600">✓ Accepted and learned.</span>';
};
$('rejectBtn').onclick = () => { if(current) $('correction').classList.toggle('open'); };
$('submitCorrectionBtn').onclick = async () => {
  if(!current) return;
  const row={...current.row};
  labelFields.forEach(f=>row[f]=$(`c-${f}`).value);
  row.keyword=$('keywordInput').value; row.teachingNote=$('teachingNoteInput').value; row.previous=current.row;
  const res=await fetch('/api/correct',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(row)});
  const data=await res.json(); current=data; renderResult(data.row); fillCorrection(data.row);
  $('raw').textContent=JSON.stringify(data,null,2);
  $('meta').innerHTML=`<span style="color:var(--good);font-weight:600">✓ ${data.reason||'Correction saved and learned.'}</span>`;
  $('correction').classList.remove('open'); await health();
};
$('clearBtn').onclick = () => { $('postText').value=''; $('comment').value=''; };
renderResult({}); health().then(()=>analyze(false));
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    annotator: LearningAnnotator

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._html(HTML)
        elif path == "/api/health":
            self._json({
                "ok": True,
                "rows": len(self.annotator.rows),
                "learned_count": self.annotator.learned_count,
                "mode": self.annotator.mode,
                "taxonomy": self.annotator.taxonomy,
                "recent": list(self.annotator.recent),
                "feedback": self.annotator.recent_feedback(),
            })
        else:
            self._json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/annotate":
                result = self.annotator.annotate(
                    data.get("postText", ""), data.get("comment", ""),
                    data.get("id", "demo"), learn=bool(data.get("learn", False))
                )
                self._json(self._pack(result))
            elif path == "/api/accept":
                # Record accept signal for adaptive thresholds, then persist
                self.annotator.record_accept(data)
                result = self.annotator.correct(data)
                self._json(self._pack(result))
            elif path in ("/api/learn", "/api/correct"):
                result = self.annotator.correct(data)
                self._json(self._pack(result))
            else:
                self._json({"error": "Not found"}, 404)
        except Exception as exc:
            self._json({"error": str(exc)}, 500)

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

    def _pack(self, result):
        return {"row": result.row, "source": result.source, "confidence": result.confidence, "reason": result.reason, "neighbors": result.neighbors, "learned": result.learned, "skipped": result.skipped}

    def _html(self, content: str) -> None:
        data = content.encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def _json(self, payload: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QC-RAG dashboard.")
    parser.add_argument("--reference", default="/Users/lisan/Downloads/Nestle-Annotations.csv")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    Handler.annotator = LearningAnnotator(args.reference, dry_run=args.dry_run)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"QC-RAG dashboard running at http://{args.host}:{args.port}")
    print(f"Mode: {Handler.annotator.mode}")
    server.serve_forever()


if __name__ == "__main__":
    main()

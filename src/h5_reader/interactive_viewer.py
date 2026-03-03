"""Local web server for interactive HDF5 file exploration.

Run:  python -m src.h5_reader.interactive_viewer [directory] [port]

Opens a browser with a file-manager panel on the left where you can:
  - Browse .h5 files in any directory (including network shares)
  - Open files  → extracts channels and adds traces to the chart
  - Close files → removes their traces from the chart
  - Toggle individual channels via the Plotly legend

Features (via Plotly.js):
  - Zoom (box-select or scroll-wheel), Pan (Shift+drag)
  - Range slider for time-window selection
  - Hover tooltips showing exact time, value, channel name
  - Export to PNG
"""
from __future__ import annotations

import sys
import io
import json
import threading
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import h5py
import numpy as np

# Fix encoding for Windows consoles
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ──────────────────────────────────────────────────────────
#  HDF5 helpers
# ──────────────────────────────────────────────────────────

def open_h5(p: Path) -> h5py.File:
    try:
        return h5py.File(str(p), "r")
    except OSError:
        return h5py.File(str(p), "r", libver="latest", swmr=True)


def classify_file(name: str) -> str:
    if "EQDD1" in name:
        return "EQDD1"
    if "EQDD2" in name:
        return "EQDD2"
    if "PS-DAQ" in name and "Processed" in name:
        return "PS-DAQ-Processed"
    if "PS-DAQ" in name:
        return "PS-DAQ-Raw"
    return "OTHER"


def extract_file_channels(filepath: str, max_rows: int = 50_000) -> dict:
    """Extract channels from a single HDF5 file. Returns JSON-serializable dict."""
    p = Path(filepath)
    family = classify_file(p.name)
    channels: dict[str, dict] = {}

    f = open_h5(p)
    try:
        for k in sorted(f.keys()):
            if not k.startswith("DataStream_"):
                continue
            ds = f[k]
            pv = k
            if "channels_info" in ds and ds["channels_info"].shape[0] > 0:
                raw = ds["channels_info"][0]["pv_name"]
                pv = raw.decode("utf-8", errors="replace").strip("\x00").strip() or k
            if "block_headers" not in ds or ds["block_headers"].shape[0] == 0:
                continue
            if "payloads" not in ds:
                continue
            pay_ds = ds["payloads"]
            if pay_ds.shape[0] == 0:
                continue
            if pay_ds.dtype.names is None or "avg" not in pay_ds.dtype.names:
                continue

            n_rows = min(pay_ds.shape[0], max_rows)
            bh = ds["block_headers"][:n_rows]
            pay = pay_ds[:n_rows]

            ts = bh["timestamp"].astype(np.float64) / 1e9
            avg = pay["avg"].astype(np.float64)
            mn = pay["min"].astype(np.float64) if "min" in pay.dtype.names else avg
            mx = pay["max"].astype(np.float64) if "max" in pay.dtype.names else avg
            n = min(len(ts), len(avg))

            # Downsample for browser performance
            t_arr, avg_arr, mn_arr, mx_arr = ts[:n], avg[:n], mn[:n], mx[:n]
            idx = _downsample(avg_arr)
            t_arr = t_arr[idx]
            avg_arr = avg_arr[idx]
            mn_arr = mn_arr[idx]
            mx_arr = mx_arr[idx]

            # Convert to relative hours
            t0 = float(t_arr[0]) if len(t_arr) > 0 else 0.0
            t_hours = ((t_arr - t0) / 3600.0).tolist()

            short = pv.split(":")[-1].replace("@DS:0_0125", "").replace("@DS:0_998", "") if ":" in pv else pv

            channels[pv] = {
                "short": short,
                "family": family,
                "t": t_hours,
                "avg": avg_arr.tolist(),
                "min": mn_arr.tolist(),
                "max": mx_arr.tolist(),
                "points": len(t_hours),
            }
    finally:
        f.close()

    return channels


def _downsample(arr: np.ndarray, max_points: int = 8000) -> np.ndarray:
    if len(arr) <= max_points:
        return np.arange(len(arr))
    step = len(arr) // (max_points // 2)
    indices = []
    for i in range(0, len(arr) - step, step):
        chunk = arr[i: i + step]
        indices.append(i + int(np.argmin(chunk)))
        indices.append(i + int(np.argmax(chunk)))
    return np.array(sorted(set(indices)))


# ──────────────────────────────────────────────────────────
#  In-memory state
# ──────────────────────────────────────────────────────────

class AppState:
    def __init__(self, default_dir: str):
        self.default_dir = default_dir
        self.opened_files: dict[str, dict] = {}   # filepath -> channels dict
        self.lock = threading.Lock()

STATE: AppState | None = None


# ──────────────────────────────────────────────────────────
#  HTTP server
# ──────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # quiet

    def _json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, html: str):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ── GET ──
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/":
            self._html(VIEWER_HTML)
        elif path == "/api/files":
            directory = qs.get("dir", [STATE.default_dir])[0]
            self._list_files(unquote(directory))
        elif path == "/api/state":
            self._get_state()
        else:
            self.send_error(404)

    # ── POST ──
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length > 0 else {}

        if path == "/api/open":
            self._open_file(body)
        elif path == "/api/close":
            self._close_file(body)
        elif path == "/api/close_all":
            self._close_all()
        else:
            self.send_error(404)

    # ── Handlers ──
    def _list_files(self, directory: str):
        try:
            p = Path(directory)
            if not p.exists():
                self._json({"error": f"Directory not found: {directory}"}, 404)
                return
            items = []
            parent = str(p.parent)
            if parent != str(p):
                items.append({"name": "..", "path": parent, "type": "dir"})
            for child in sorted(p.iterdir()):
                if child.is_dir():
                    items.append({"name": child.name, "path": str(child), "type": "dir"})
                elif child.suffix.lower() in (".h5", ".hdf5", ".hdf", ".he5", ".nxs"):
                    try:
                        size_mb = child.stat().st_size / (1024 * 1024)
                    except OSError:
                        size_mb = 0
                    with STATE.lock:
                        is_open = str(child) in STATE.opened_files
                    items.append({
                        "name": child.name, "path": str(child), "type": "file",
                        "size_mb": round(size_mb, 1), "is_open": is_open,
                    })
            self._json({"directory": str(p), "items": items})
        except PermissionError:
            self._json({"error": f"Permission denied: {directory}"}, 403)
        except Exception as exc:
            self._json({"error": str(exc)}, 500)

    def _open_file(self, body: dict):
        filepath = body.get("path", "")
        if not filepath:
            self._json({"error": "No path provided"}, 400)
            return
        with STATE.lock:
            if filepath in STATE.opened_files:
                self._json({"status": "already_open", "channels": STATE.opened_files[filepath]})
                return
        try:
            print(f"  Opening: {Path(filepath).name} ...")
            sys.stdout.flush()
            channels = extract_file_channels(filepath)
            with STATE.lock:
                STATE.opened_files[filepath] = channels
            print(f"    -> {len(channels)} channels extracted")
            sys.stdout.flush()
            self._json({"status": "ok", "path": filepath, "channels": channels})
        except Exception as exc:
            self._json({"error": str(exc)}, 500)

    def _close_file(self, body: dict):
        filepath = body.get("path", "")
        with STATE.lock:
            removed = STATE.opened_files.pop(filepath, None)
        if removed:
            print(f"  Closed: {Path(filepath).name}")
            sys.stdout.flush()
            self._json({"status": "ok", "path": filepath})
        else:
            self._json({"status": "not_found"}, 404)

    def _close_all(self):
        with STATE.lock:
            count = len(STATE.opened_files)
            STATE.opened_files.clear()
        print(f"  Closed all ({count} files)")
        sys.stdout.flush()
        self._json({"status": "ok", "closed": count})

    def _get_state(self):
        with STATE.lock:
            data = {fp: list(chs.keys()) for fp, chs in STATE.opened_files.items()}
        self._json({"opened_files": data})


# ──────────────────────────────────────────────────────────
#  Embedded HTML / JS frontend
# ──────────────────────────────────────────────────────────

VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>HDF5 Interactive Viewer</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    *{box-sizing:border-box;margin:0;padding:0}
    body{font-family:'Segoe UI',Arial,sans-serif;background:#f0f2f5;display:flex;height:100vh;overflow:hidden}

    /* Sidebar */
    .sb{width:370px;min-width:260px;background:#fff;border-right:1px solid #ddd;display:flex;flex-direction:column;overflow:hidden}
    .sb-hdr{padding:12px 16px;background:#0066cc;color:#fff;font-size:15px;font-weight:600;display:flex;align-items:center;gap:8px}
    .sb-hdr svg{width:18px;height:18px;fill:#fff}
    .dir-bar{display:flex;gap:6px;padding:8px 10px;border-bottom:1px solid #eee;background:#fafafa}
    .dir-bar input{flex:1;font-size:12px;padding:5px 8px;border:1px solid #ccc;border-radius:4px;font-family:inherit}
    .dir-bar button{padding:5px 12px;font-size:12px;border:none;background:#0066cc;color:#fff;border-radius:4px;cursor:pointer;white-space:nowrap}
    .dir-bar button:hover{background:#0055aa}
    .flist{flex:1;overflow-y:auto;padding:2px 0}
    .fi{display:flex;align-items:center;gap:8px;padding:7px 12px;cursor:pointer;border-bottom:1px solid #f5f5f5;font-size:13px;transition:background .12s}
    .fi:hover{background:#f0f6ff}
    .fi.dir .icon::before{content:'📁'}
    .fi.h5 .icon::before{content:'📊'}
    .fi .fname{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .fi .fmeta{font-size:11px;color:#999;white-space:nowrap}
    .fi .fbtn{padding:3px 10px;font-size:11px;border:none;border-radius:3px;cursor:pointer;min-width:48px;text-align:center}
    .btn-open{background:#28a745;color:#fff}.btn-open:hover{background:#218838}
    .btn-close{background:#dc3545;color:#fff}.btn-close:hover{background:#c82333}
    .btn-load{background:#6c757d;color:#fff;cursor:wait}
    .sb-ft{padding:8px 12px;border-top:1px solid #eee;background:#fafafa;display:flex;gap:6px;align-items:center}
    .sb-ft .stats{flex:1;font-size:11px;color:#666}
    .sb-ft button{padding:4px 10px;font-size:11px;border:1px solid #dc3545;background:#fff;color:#dc3545;border-radius:3px;cursor:pointer}
    .sb-ft button:hover{background:#dc3545;color:#fff}

    /* Resize */
    .rh{width:5px;cursor:col-resize;background:#ddd}.rh:hover{background:#0066cc}

    /* Main */
    .main{flex:1;display:flex;flex-direction:column;overflow:hidden}
    .help{background:#e8f4fd;border-bottom:1px solid #b8daff;padding:6px 16px;font-size:12px;color:#333}
    .help b{color:#0066cc}
    .tbar{padding:10px 16px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
    .tbar .title{font-size:16px;font-weight:600;color:#333;flex:1}
    .ftabs{display:flex;gap:6px}
    .ftab{padding:5px 14px;border:2px solid #0066cc;border-radius:16px;cursor:pointer;background:#fff;color:#0066cc;font-size:12px;font-weight:600;transition:all .2s}
    .ftab:hover{background:#e8f4fd}.ftab.active{background:#0066cc;color:#fff}
    .chart-area{flex:1;overflow-y:auto;padding:12px}
    .cbox{background:#fff;border-radius:8px;box-shadow:0 2px 6px rgba(0,0,0,.08);padding:10px;margin-bottom:16px}
    .empty{text-align:center;padding:80px 20px;color:#999;font-size:15px}
  </style>
</head>
<body>

<!-- sidebar -->
<div class="sb" id="sb">
  <div class="sb-hdr">
    <svg viewBox="0 0 24 24"><path d="M20 6h-8l-2-2H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V8c0-1.1-.9-2-2-2z"/></svg>
    HDF5 File Manager
  </div>
  <div class="dir-bar">
    <input id="dirIn" type="text" placeholder="Directory path..." />
    <button onclick="browse()">Browse</button>
  </div>
  <div class="flist" id="flist"><div class="empty">Enter a directory path above</div></div>
  <div class="sb-ft">
    <span class="stats" id="stats">No files open</span>
    <button onclick="closeAll()">Close All</button>
  </div>
</div>

<div class="rh" id="rh"></div>

<!-- main -->
<div class="main">
  <div class="help">
    <b>Zoom:</b> box-drag / scroll &nbsp;|&nbsp;
    <b>Pan:</b> Shift+drag &nbsp;|&nbsp;
    <b>Range:</b> slider below chart &nbsp;|&nbsp;
    <b>Hover:</b> inspect values &nbsp;|&nbsp;
    <b>Legend click:</b> toggle &nbsp;|&nbsp;
    <b>Dbl-click:</b> isolate / reset
  </div>
  <div class="tbar">
    <span class="title">Channels</span>
    <div class="ftabs" id="ftabs"></div>
  </div>
  <div class="chart-area" id="chartArea">
    <div class="empty" id="emptyMsg">Open HDF5 files from the left panel to start.</div>
  </div>
</div>

<script>
/* ═══════ state ═══════ */
const opened = {};        // path -> {channels:{...}}
let curFamily = null;

/* ═══════ browse ═══════ */
const dirIn = document.getElementById('dirIn');
const flist = document.getElementById('flist');

async function browse(dir) {
  const t = dir || dirIn.value.trim();
  if (!t) return;
  dirIn.value = t;
  flist.innerHTML = '<div class="empty">Loading…</div>';
  try {
    const r = await fetch('/api/files?dir=' + encodeURIComponent(t));
    const d = await r.json();
    if (d.error) { flist.innerHTML = '<div class="empty">' + d.error + '</div>'; return; }
    dirIn.value = d.directory;
    renderList(d.items);
  } catch(e) { flist.innerHTML = '<div class="empty">Error: ' + e.message + '</div>'; }
}
dirIn.addEventListener('keydown', e => { if (e.key === 'Enter') browse(); });

function renderList(items) {
  flist.innerHTML = '';
  if (!items.length) { flist.innerHTML = '<div class="empty">No HDF5 files here</div>'; return; }
  items.forEach(it => {
    const el = document.createElement('div');
    el.className = 'fi ' + (it.type === 'dir' ? 'dir' : 'h5');
    if (it.type === 'dir') {
      el.innerHTML = '<span class="icon"></span><span class="fname" title="' + esc(it.path) + '">' + esc(it.name) + '</span>';
      el.onclick = () => browse(it.path);
    } else {
      const isO = !!opened[it.path];
      el.innerHTML = '<span class="icon"></span>' +
        '<span class="fname" title="' + esc(it.path) + '">' + esc(it.name) + '</span>' +
        '<span class="fmeta">' + it.size_mb + ' MB</span>' +
        '<button class="fbtn ' + (isO ? 'btn-close' : 'btn-open') + '" data-p="' + esc(it.path) + '"' +
        ' onclick="event.stopPropagation();toggle(this)">' + (isO ? 'Close' : 'Open') + '</button>';
    }
    flist.appendChild(el);
  });
}

function esc(s) { return s.replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

/* ═══════ open / close ═══════ */
async function toggle(btn) {
  const p = btn.dataset.p;
  if (opened[p]) await doClose(p, btn); else await doOpen(p, btn);
}

async function doOpen(path, btn) {
  btn.className = 'fbtn btn-load'; btn.textContent = '…';
  try {
    const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path})});
    const d = await r.json();
    if (d.error) { alert('Open error:\n' + d.error); btn.className='fbtn btn-open'; btn.textContent='Open'; return; }
    opened[path] = {channels: d.channels};
    rebuild();
    updStats();
    btn.className = 'fbtn btn-close'; btn.textContent = 'Close';
  } catch(e) { alert(e.message); btn.className='fbtn btn-open'; btn.textContent='Open'; }
}

async function doClose(path, btn) {
  try { await fetch('/api/close', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path})}); } catch(e){}
  delete opened[path];
  rebuild();
  updStats();
  if (btn) { btn.className='fbtn btn-open'; btn.textContent='Open'; }
}

async function closeAll() {
  try { await fetch('/api/close_all', {method:'POST'}); } catch(e){}
  for (const k of Object.keys(opened)) delete opened[k];
  rebuild();
  updStats();
  flist.querySelectorAll('.btn-close').forEach(b => { b.className='fbtn btn-open'; b.textContent='Open'; });
}

function updStats() {
  const nf = Object.keys(opened).length;
  let nc = 0;
  for (const v of Object.values(opened)) nc += Object.keys(v.channels).length;
  document.getElementById('stats').textContent = nf ? nf + ' file(s), ' + nc + ' channel(s)' : 'No files open';
}

/* ═══════ charting ═══════ */
function families() {
  const fam = {};
  for (const [fp, fd] of Object.entries(opened)) {
    for (const [pv, ch] of Object.entries(fd.channels)) {
      if (pv.toUpperCase().includes('TIMESTAMP')) continue;
      const f = ch.family || 'OTHER';
      (fam[f] = fam[f] || []).push({pv, ch, fp});
    }
  }
  return fam;
}

const COLORS = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf',
                '#aec7e8','#ffbb78','#98df8a','#ff9896','#c5b0d5','#c49c94','#f7b6d2','#c7c7c7','#dbdb8d','#9edae5'];

function rebuild() {
  const fam = families();
  const names = Object.keys(fam).sort();
  const ca = document.getElementById('chartArea');
  const tabs = document.getElementById('ftabs');
  ca.innerHTML = ''; tabs.innerHTML = '';

  if (!names.length) {
    ca.innerHTML = '<div class="empty">Open HDF5 files from the left panel to start.</div>';
    curFamily = null; return;
  }
  if (!curFamily || !fam[curFamily]) curFamily = names[0];

  names.forEach(n => {
    const t = document.createElement('div');
    t.className = 'ftab' + (n === curFamily ? ' active' : '');
    t.textContent = n;
    t.onclick = () => { curFamily = n; rebuild(); };
    tabs.appendChild(t);
  });

  const entries = fam[curFamily];
  const box = document.createElement('div'); box.className = 'cbox';
  const cd = document.createElement('div'); cd.id = 'mainChart';
  box.appendChild(cd); ca.appendChild(box);

  const traces = []; let ci = 0;
  entries.forEach(({pv, ch, fp}) => {
    const short = ch.short || pv;
    const fn = fp.split(/[/\\]/).pop().substring(0, 25);
    const lbl = short;
    const c = COLORS[ci % COLORS.length]; ci++;
    const cFill = c + '18';   // hex alpha for fill

    // min-max band
    traces.push({x:ch.t, y:ch.max, name:lbl+' max', type:'scatter', mode:'lines',
      line:{width:0,color:c}, legendgroup:lbl, showlegend:false, hoverinfo:'skip'});
    traces.push({x:ch.t, y:ch.min, name:lbl+' min', type:'scatter', mode:'lines',
      line:{width:0}, fill:'tonexty', fillcolor:cFill,
      legendgroup:lbl, showlegend:false, hoverinfo:'skip'});
    // avg
    traces.push({x:ch.t, y:ch.avg, name:lbl, type:'scatter', mode:'lines',
      line:{width:1.3, color:c}, legendgroup:lbl, showlegend:true,
      hovertemplate:'<b>'+short+'</b><br>Time: %{x:.4f} h<br>Value: %{y:.6g}<extra>'+fn+'</extra>'});
  });

  const layout = {
    title:{text: curFamily + ' \u2014 ' + entries.length + ' channel(s)', font:{size:15}},
    xaxis:{title:'Time (hours)', rangeslider:{visible:true, thickness:0.06}},
    yaxis:{title:'Value'},
    hovermode:'x unified',
    legend:{orientation:'h', yanchor:'bottom', y:1.02, xanchor:'right', x:1, font:{size:10}},
    margin:{l:60,r:30,t:70,b:40},
    height: Math.max(500, window.innerHeight - 170)
  };
  const cfg = {scrollZoom:true, displayModeBar:true,
    modeBarButtonsToAdd:['select2d','lasso2d'],
    toImageButtonOptions:{format:'png', filename:'trends_'+curFamily, height:800, width:1600, scale:2}};

  Plotly.newPlot('mainChart', traces, layout, cfg);
}

/* ═══════ sidebar resize ═══════ */
(function(){
  const h=document.getElementById('rh'), sb=document.getElementById('sb');
  let sx,sw;
  h.addEventListener('mousedown',e=>{sx=e.clientX;sw=sb.offsetWidth;
    document.addEventListener('mousemove',mv);
    document.addEventListener('mouseup',()=>document.removeEventListener('mousemove',mv),{once:true});
  });
  function mv(e){const w=sw+(e.clientX-sx);if(w>200&&w<700)sb.style.width=w+'px';}
})();

window.addEventListener('resize',()=>{const e=document.getElementById('mainChart');if(e)Plotly.Plots.resize(e);});

/* ═══════ init ═══════ */
(async()=>{
  try{
    const r=await fetch('/api/files?dir=');
    const d=await r.json();
    if(d.directory){dirIn.value=d.directory;renderList(d.items||[]);}
  }catch(e){}
})();
</script>
</body>
</html>
"""


# ──────────────────────────────────────────────────────────
#  Main entry point
# ──────────────────────────────────────────────────────────

def main() -> None:
    default_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765

    global STATE
    STATE = AppState(default_dir)

    server = HTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"HDF5 Interactive Viewer running at {url}")
    print(f"Default directory: {default_dir}")
    print("Press Ctrl+C to stop.\n")
    sys.stdout.flush()

    threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
from pyproj import Transformer
import folium
from folium.plugins import Draw
from streamlit_folium import st_folium
import os
import time
import inspect
import html
import json
import streamlit.components.v1 as components

# --- 1. ページ基本設定 ---
st.set_page_config(page_title="緯度経度変換ツール", layout="wide")
st.title("緯度経度変換ツール")

# --- 2. ユーティリティ関数 ---
_WIDTH_KW_CACHE = {}

def w_full(func):
    """「幅いっぱいに広げる」指定を、Streamlitのバージョンに合わせて自動で切り替える。

    新API (width="stretch") と旧API (use_container_width=True) は
    ウィジェットごとに対応時期が異なるため、実際の引数定義を見て判定する。
    width の既定値が文字列なら新API、そうでなければ旧APIとみなす。
    """
    key = getattr(func, "__qualname__", str(func))
    if key not in _WIDTH_KW_CACHE:
        kw = {"use_container_width": True}
        try:
            params = inspect.signature(func).parameters
            if "width" in params and isinstance(params["width"].default, str):
                kw = {"width": "stretch"}
            elif "use_container_width" not in params:
                kw = {}
        except (TypeError, ValueError):
            pass
        _WIDTH_KW_CACHE[key] = kw
    return _WIDTH_KW_CACHE[key]

def decimal_to_dms(deg):
    """10進法度をDMS形式(度分秒)の文字列に変換"""
    d = int(deg)
    m = int((deg - d) * 60)
    s = (deg - d - m / 60) * 3600
    return f"{d}°{m:02d}'{s:07.4f}\""

@st.cache_resource
def load_geoid_data():
    """ジオイドモデルの読み込み"""
    data = {}
    if os.path.exists("geoid2024.npz"):
        try:
            data["2024"] = np.load("geoid2024.npz")["grid"]
        except: pass
    if os.path.exists("geoid2011.npz"):
        try:
            loader = np.load("geoid2011.npz")
            data["2011"] = loader["grid"]
            data["2011_h"] = loader["header"]
        except: pass
    return data

geoid_db = load_geoid_data()

def get_geoid_height(lat, lon, model_name):
    """ジオイド高の計算（バイリニア補間）"""
    if model_name == "使用しない" or not geoid_db:
        return 0.0
    try:
        if model_name == "ジオイド2024":
            g = geoid_db.get("2024")
            if g is None: return 0.0
            r, c = (50.0 - lat) * 60.0, (lon - 120.0) * (60.0 / 1.5)
        elif model_name == "日本のジオイド2011":
            g, h = geoid_db.get("2011"), geoid_db.get("2011_h")
            if g is None or h is None: return 0.0
            r, c = (lat - h[0]) / h[2], (lon - h[1]) / h[3]
        else:
            return 0.0
            
        r0, c0 = int(np.floor(r)), int(np.floor(c))
        r1, c1 = r0 + 1, c0 + 1
        
        if r1 >= g.shape[0] or c1 >= g.shape[1] or r0 < 0 or c0 < 0:
            return 0.0
        v = [g[r0, c0], g[r0, c1], g[r1, c0], g[r1, c1]]
        if any(x > 900 for x in v): return 0.0
        
        dr, dc = r - r0, c - c0
        return round((1-dr)*(1-dc)*v[0] + (1-dr)*dc*v[1] + dr*(1-dc)*v[2] + dr*dc*v[3], 4)
    except:
        return 0.0

def read_csv_auto(uploaded_file):
    """CSV読み込み（ヘッダー自動判定）"""
    uploaded_file.seek(0)
    first_line = uploaded_file.readline().decode("shift-jis", errors="replace").strip()
    uploaded_file.seek(0)
    cols = first_line.split(",")
    try:
        float(cols[1])
        float(cols[2])
        df = pd.read_csv(uploaded_file, encoding="shift-jis", header=None)
    except (ValueError, IndexError):
        df = pd.read_csv(uploaded_file, encoding="shift-jis", header=0)
    
    if df.shape[1] < 4:
        raise ValueError("CSVは最低4列（点名, X, Y, H）必要です。")
    df = df.iloc[:, :4]
    df.columns = ["点名", "X", "Y", "H"]
    df["X"] = pd.to_numeric(df["X"], errors="coerce")
    df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
    df["H"] = pd.to_numeric(df["H"], errors="coerce")
    return df.dropna(subset=["X", "Y", "H"])

def build_kml(res_data, kml_export_type, non_point_features):
    """【DJI Pilot 2 / Googleマイマップ完全対応版】KML生成"""
    def escape_xml(text):
        """XML特殊文字を確実にエスケープする"""
        return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    lines = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append('<kml xmlns="http://www.opengis.net/kml/2.2">')
    lines.append("  <Document>")
    lines.append(f"    <name>spatial_data_{int(time.time())}</name>")
    
    # スタイル定義
    lines += [
        '    <Style id="poly_style"><LineStyle><color>ffff0000</color><width>2</width></LineStyle><PolyStyle><color>6400ffff</color><fill>1</fill><outline>1</outline></PolyStyle></Style>',
        '    <Style id="line_style"><LineStyle><color>ff0000ff</color><width>3</width></LineStyle></Style>',
        '    <Style id="point_style"><IconStyle><Icon><href>https://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href></Icon></IconStyle></Style>',
    ]

    # ポイント出力 (Folderタグを廃止し、Document直下にPlacemarkを配置)
    if "ポイント" in kml_export_type and res_data is not None:
        for _, r in res_data.iterrows():
            safe_name = escape_xml(r["点名"])
            lines += [
                "    <Placemark>",
                f"      <name>{safe_name}</name>",
                "      <styleUrl>#point_style</styleUrl>",
                f"      <Point><coordinates>{r['経度']},{r['緯度']},{r['楕円体高']}</coordinates></Point>",
                "    </Placemark>",
            ]

    # 図形出力 (DJI Pilot 2が認識できるようタグ構造と改行フォーマットをGoogle仕様に完全統一)
    if "図形" in kml_export_type and non_point_features:
        poly_count, line_count = 1, 1
        for feat in non_point_features:
            geom = feat.get("geometry", {})
            g_type, coords = geom.get("type"), geom.get("coordinates", [])
            if g_type == "Polygon":
                ring = list(coords[0])
                if len(ring) < 3: continue
                if ring[0] != ring[-1]: ring.append(ring[0])
                
                # 座標を1点ずつ改行してインデントを揃える
                coord_lines = "\n".join(f"              {c[0]},{c[1]},0" for c in ring)
                lines += [
                    "    <Placemark>",
                    f"      <name>Polygon_{poly_count}</name>",
                    "      <styleUrl>#poly_style</styleUrl>",
                    "      <Polygon>",
                    "        <outerBoundaryIs>",
                    "          <LinearRing>",
                    "            <tessellate>1</tessellate>",
                    "            <coordinates>",
                    f"{coord_lines}",
                    "            </coordinates>",
                    "          </LinearRing>",
                    "        </outerBoundaryIs>",
                    "      </Polygon>",
                    "    </Placemark>"
                ]
                poly_count += 1
            elif g_type == "LineString":
                if len(coords) < 2: continue
                coord_lines = "\n".join(f"              {c[0]},{c[1]},0" for c in coords)
                lines += [
                    "    <Placemark>",
                    f"      <name>Line_{line_count}</name>",
                    "      <styleUrl>#line_style</styleUrl>",
                    "      <LineString>",
                    "        <tessellate>1</tessellate>",
                    "        <coordinates>",
                    f"{coord_lines}",
                    "        </coordinates>",
                    "      </LineString>",
                    "    </Placemark>"
                ]
                line_count += 1

    lines.append("  </Document>")
    lines.append("</kml>")
    return "\n".join(lines).encode("utf-8")

PRINT_NUM_COLS = {"X", "Y", "標高H", "緯度", "経度", "ジオイド高", "楕円体高", "楕円体高+アンテナ高"}

def build_print_html(df, meta):
    """座標変換結果一覧だけの印刷用HTMLを生成（A4横・ヘッダー行は各ページに繰り返し）"""
    esc = lambda v: html.escape(str(v))
    cols = list(df.columns)
    head = "<th>No.</th>" + "".join(f"<th>{esc(c)}</th>" for c in cols)
    body = []
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        tds = "".join(f'<td class="num">{esc(r[c])}</td>' if c in PRINT_NUM_COLS else f"<td>{esc(r[c])}</td>" for c in cols)
        body.append(f'<tr><td class="num">{i}</td>{tds}</tr>')
    meta_html = "".join(f"<span>{esc(k)}: {esc(v)}</span>" for k, v in meta.items())
    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><title>座標変換結果一覧</title>
<style>
@page {{ size: A4 landscape; margin: 10mm; }}
body {{ font-family: "Yu Gothic", "Meiryo", "Hiragino Sans", sans-serif; color: #000; margin: 16px; font-size: 10px; }}
h1 {{ font-size: 16px; margin: 0 0 6px; }}
.meta {{ display: flex; flex-wrap: wrap; gap: 2px 18px; margin-bottom: 8px; font-size: 10px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #555; padding: 2px 4px; }}
th {{ background: #eee; white-space: nowrap; }}
td.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
thead {{ display: table-header-group; }}
tr {{ page-break-inside: avoid; break-inside: avoid; }}
/* 【追加】1行ごとの色分け（薄い青／薄い赤） */
body.stripe-blue tbody tr:nth-child(even) td {{ background: #e3effb; }}
body.stripe-red  tbody tr:nth-child(even) td {{ background: #fde6e6; }}
th, td {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.toolbar {{ margin-bottom: 12px; }}
.toolbar button {{ font-size: 13px; padding: 4px 14px; margin-right: 6px; cursor: pointer; }}
@media print {{
  .toolbar {{ display: none; }}
  body {{ margin: 0; }}
}}
.toolbar label {{ font-size: 13px; margin-left: 12px; margin-right: 4px; }}
</style></head><body class="stripe-blue">
<div class="toolbar"><button onclick="window.print()">🖨 印刷</button><button onclick="window.close()">閉じる</button>
<label>行の色:</label><button onclick="document.body.className='stripe-blue'">薄い青</button><button onclick="document.body.className='stripe-red'">薄い赤</button><button onclick="document.body.className=''">なし</button></div>
<h1>座標変換結果一覧</h1>
<div class="meta">{meta_html}<span>出力日時: __PRINTED_AT__</span></div>
<table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>
</body></html>"""

MAP_PRINT_TEMPLATE = r"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><title>座標プロット図</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
<style id="page-style">@page { size: A4 landscape; margin: 8mm; }</style>
<style>
body { font-family: "Yu Gothic", "Meiryo", "Hiragino Sans", sans-serif; color: #000; margin: 0; background: #e9e9e9; }
.toolbar { position: sticky; top: 0; z-index: 2000; background: #fff; border-bottom: 1px solid #ccc; padding: 8px 12px;
           display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; font-size: 13px; }
.toolbar select, .toolbar button { font-size: 13px; padding: 3px 8px; cursor: pointer; }
.toolbar .main { font-weight: bold; padding: 4px 16px; }
.toolbar .hint { color: #666; font-size: 12px; width: 100%; }
.sheet { background: #fff; margin: 16px auto; box-shadow: 0 1px 6px rgba(0,0,0,.3); box-sizing: border-box; padding: 0; }
.head { height: 14mm; overflow: hidden; display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; padding-bottom: 1.5mm; box-sizing: border-box; }
.head h1 { font-size: 16px; margin: 0; outline: none; }
.head h1:focus { background: #fffbe0; }
.meta { font-size: 10px; display: flex; flex-wrap: wrap; gap: 2px 14px; justify-content: flex-end; }
#map { border: 1px solid #333; box-sizing: border-box; background: #fff; }
.pt-label { background: rgba(255,255,255,.85); border: 1px solid #c00; border-radius: 2px; box-shadow: none;
            padding: 0 3px; font-size: 11px; font-weight: bold; color: #000; }
.pt-label::before { display: none; }
body.nolabels .pt-label { display: none; }
.north { position: absolute; top: 10px; right: 10px; z-index: 1000; background: rgba(255,255,255,.85); border: 1px solid #333;
         border-radius: 3px; text-align: center; font: bold 12px sans-serif; padding: 2px 6px; line-height: 1.1; }
.leaflet-control-scale-line { background: rgba(255,255,255,.85); border-color: #000; color: #000; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
@media print {
  body { background: #fff; }
  .toolbar { display: none; }
  .sheet { margin: 0; box-shadow: none; }
  .leaflet-control-zoom { display: none; }
}
</style></head><body>
<div class="toolbar">
  <label>用紙 <select id="paper">
    <option value="A4,landscape">A4 横</option><option value="A4,portrait">A4 縦</option>
    <option value="A3,landscape">A3 横</option><option value="A3,portrait">A3 縦</option></select></label>
  <label>背景 <select id="base">
    <option value="photo">航空写真</option><option value="std">標準地図</option><option value="pale">淡色地図</option></select></label>
  <label>縮尺 <select id="scale">
    <option value="free">自由（マウスで拡大縮小）</option>
    <option value="500">1/500</option><option value="1000">1/1,000</option><option value="2500">1/2,500</option>
    <option value="5000">1/5,000</option><option value="10000">1/10,000</option><option value="25000">1/25,000</option>
    <option value="50000">1/50,000</option><option value="custom">任意入力…</option></select></label>
  <label><input type="checkbox" id="labels" checked> 点名を表示</label>
  <label><input type="checkbox" id="shapes" checked> 図形を表示</label>
  <button id="fit">全点表示</button>
  <button class="main" onclick="window.print()">🖨 印刷</button>
  <button onclick="window.close()">閉じる</button>
  <div class="hint">地図をドラッグして範囲を決め、ホイールまたは「縮尺」で大きさを調整してから印刷してください。題名はクリックで書き換えできます。
  印刷ダイアログの「倍率」は「デフォルト（100%）」のままにしてください（縮尺どおりに印刷されます）。</div>
</div>
<div class="sheet" id="sheet">
  <div class="head">
    <h1 contenteditable="true" spellcheck="false">座標プロット図</h1>
    <div class="meta">__META__<span id="scale-text"></span><span>出力日時: __PRINTED_AT__</span></div>
  </div>
  <div id="map" style="position:relative"><div class="north">▲<br>N</div></div>
</div>
<script>
(function init() {
  if (!window.L) { setTimeout(init, 100); return; }
  var DATA = __DATA__;
  var PAPERS = { A4: [297, 210], A3: [420, 297] };
  var MARGIN = 8, HEAD = 14;
  var MM_PER_PX = 25.4 / 96;           // CSSの1px = 1/96インチ
  var TILES = {
    photo: "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
    std:   "https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png",
    pale:  "https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png"
  };
  var $ = function (id) { return document.getElementById(id); };

  var map = L.map("map", { zoomSnap: 0, zoomDelta: 0.5, wheelPxPerZoomLevel: 120, maxZoom: 21, attributionControl: true });
  map.attributionControl.setPrefix(false);
  L.control.scale({ imperial: false, maxWidth: 200, position: "bottomleft" }).addTo(map);
  var base = null;
  function setBase(k) {
    if (base) map.removeLayer(base);
    base = L.tileLayer(TILES[k], { maxNativeZoom: 18, maxZoom: 21, attribution: "出典：国土地理院（地理院タイル）" }).addTo(map);
  }

  var shapeLayer = L.geoJSON({ type: "FeatureCollection", features: DATA.shapes },
    { style: { color: "#0050ff", weight: 2, fillColor: "#ffff00", fillOpacity: 0.25 } }).addTo(map);
  var ptLayer = L.layerGroup().addTo(map);
  DATA.points.forEach(function (p) {
    var m = L.circleMarker([p.lat, p.lon], { radius: 5, color: "#fff", weight: 2, fillColor: "#e00000", fillOpacity: 1 });
    m.bindTooltip(p.name, { permanent: true, direction: "right", offset: [6, 0], className: "pt-label" });
    m.addTo(ptLayer);
  });

  // ---- 縮尺 ⇔ ズーム ----
  function denomAt(zoom) {
    var lat = map.getCenter().lat * Math.PI / 180;
    var mPerPx = 156543.03392 * Math.cos(lat) / Math.pow(2, zoom);
    return mPerPx / (MM_PER_PX / 1000);
  }
  function zoomFor(denom) {
    var lat = map.getCenter().lat * Math.PI / 180;
    return Math.log2(156543.03392 * Math.cos(lat) / (denom * MM_PER_PX / 1000));
  }
  var fixedDenom = null, settingZoom = false;
  function fmt(n) { return Math.round(n).toLocaleString("ja-JP"); }
  function updateScaleText() {
    if (!map._loaded) return;
    $("scale-text").textContent = fixedDenom ? "縮尺 1/" + fmt(fixedDenom) : "縮尺 約1/" + fmt(denomAt(map.getZoom()));
  }
  function applyScale(denom) {
    fixedDenom = denom;
    settingZoom = true;
    map.setZoom(zoomFor(denom), { animate: false });
    settingZoom = false;
    updateScaleText();
  }
  map.on("zoomend", function () {
    if (!settingZoom && fixedDenom && Math.abs(map.getZoom() - zoomFor(fixedDenom)) > 1e-3) {
      fixedDenom = null; $("scale").value = "free";
    }
    updateScaleText();
  });
  map.on("moveend", updateScaleText);

  // ---- 用紙サイズ ----
  function setPaper(v) {
    var a = v.split(","), wh = PAPERS[a[0]], land = a[1] === "landscape";
    var pw = land ? wh[0] : wh[1], ph = land ? wh[1] : wh[0];
    $("page-style").textContent = "@page { size: " + a[0] + " " + a[1] + "; margin: " + MARGIN + "mm; }";
    var sw = pw - 2 * MARGIN - 1, sh = ph - 2 * MARGIN - 2;
    $("sheet").style.width = sw + "mm";
    $("map").style.width = sw + "mm";
    $("map").style.height = (sh - HEAD) + "mm";
    map.invalidateSize();
    if (fixedDenom) applyScale(fixedDenom); else updateScaleText();
  }

  function fitAll() {
    var b = L.latLngBounds([]);
    DATA.points.forEach(function (p) { b.extend([p.lat, p.lon]); });
    if ($("shapes").checked && shapeLayer.getLayers().length) b.extend(shapeLayer.getBounds());
    if (!b.isValid()) { map.setView([37.7616, 140.4760], 14); return; }
    if (b.getNorthEast().equals(b.getSouthWest())) map.setView(b.getCenter(), 18);
    else map.fitBounds(b, { padding: [40, 40] });
    fixedDenom = null; $("scale").value = "free"; updateScaleText();
  }

  $("paper").onchange = function () { setPaper(this.value); };
  $("base").onchange = function () { setBase(this.value); };
  $("scale").onchange = function () {
    var v = this.value;
    if (v === "free") { fixedDenom = null; updateScaleText(); return; }
    if (v === "custom") {
      var s = prompt("縮尺の分母を入力してください（例: 1/1,200 なら 1200）", fixedDenom ? Math.round(fixedDenom) : "1000");
      var n = s ? parseFloat(String(s).replace(/[,，\s]/g, "").replace(/^1\//, "")) : NaN;
      if (!(n > 0)) { this.value = fixedDenom ? "custom" : "free"; return; }
      applyScale(n); return;
    }
    applyScale(parseFloat(v));
  };
  $("labels").onchange = function () {
    document.body.classList.toggle("nolabels", !this.checked);
  };
  $("shapes").onchange = function () { if (this.checked) shapeLayer.addTo(map); else map.removeLayer(shapeLayer); };
  $("fit").onclick = fitAll;

  $("base").value = DATA.base;
  setBase(DATA.base);
  setPaper($("paper").value);
  fitAll();
})();
</script>
</body></html>"""

def build_map_print_html(result_df, shapes, meta, base_key):
    """座標プロット図（地図）の印刷用HTMLを生成。範囲・縮尺・用紙は開いた画面で調整する"""
    pts = []
    if result_df is not None:
        for _, r in result_df.iterrows():
            try:
                la, lo = float(r["緯度"]), float(r["経度"])
            except (TypeError, ValueError):
                continue
            if np.isfinite(la) and np.isfinite(lo):
                pts.append({"name": html.escape(str(r["点名"])), "lat": la, "lon": lo})
    data = json.dumps({"points": pts, "shapes": list(shapes or []), "base": base_key}, ensure_ascii=False).replace("</", "<\\/")
    meta_html = "".join(f"<span>{html.escape(str(k))}: {html.escape(str(v))}</span>" for k, v in meta.items())
    return MAP_PRINT_TEMPLATE.replace("__META__", meta_html).replace("__DATA__", data)

def render_print_buttons(list_html, map_html):
    """【変換リスト印刷】【マップ印刷】の2つのボタン（それぞれ別ウィンドウで開く）
    ・変換リスト: 開いてすぐ印刷ダイアログを表示
    ・マップ    : 範囲・縮尺・用紙を調整してから、画面上の「印刷」で印刷
    """
    _js = lambda s: json.dumps(s, ensure_ascii=False).replace("</", "<\\/")
    btn_html = f"""
<style>
html, body {{ margin: 0; padding: 0; background: transparent; }}
button {{ font-family: "Source Sans Pro", "Yu Gothic", "Meiryo", sans-serif; font-size: 14px; padding: 6px 14px; margin-right: 8px;
      border: 1px solid rgba(49, 51, 63, 0.2); border-radius: 8px; background: #fff; color: rgb(49, 51, 63); cursor: pointer; }}
button:hover {{ border-color: #ff4b4b; color: #ff4b4b; }}
</style>
<button id="pb-list">🖨 変換リストを印刷</button><button id="pb-map">🗺 マップを印刷</button>
<script>
const DOCS = {{ list: {_js(list_html)}, map: {_js(map_html)} }};
function openDoc(kind, autoPrint) {{
  const doc = DOCS[kind].replace("__PRINTED_AT__", new Date().toLocaleString("ja-JP"));
  const w = window.open("", "_blank");
  if (!w) {{ alert("ポップアップがブロックされました。ブラウザでこのサイトのポップアップを許可してください。"); return; }}
  w.document.open(); w.document.write(doc); w.document.close();
  w.focus();
  if (autoPrint) setTimeout(function () {{ w.print(); }}, 400);
}}
document.getElementById("pb-list").addEventListener("click", function () {{ openDoc("list", true); }});
document.getElementById("pb-map").addEventListener("click", function () {{ openDoc("map", false); }});
</script>"""
    # 新しいStreamlitでは st.iframe、古いバージョンでは components.html を使う
    if hasattr(st, "iframe"): st.iframe(btn_html, height=48)
    else: components.html(btn_html, height=48)

# =============================================================================
# 初期化
# =============================================================================
for key in ["saved_polygons", "map_markers", "registered_marker_coords"]:
    if key not in st.session_state: st.session_state[key] = []

# --- 3. サイドバー設定 ---
st.sidebar.header("⚙️ 変換設定")
zone = st.sidebar.selectbox("系番号 (1-19系)", list(range(1, 20)), index=8)
use_geoid = st.sidebar.selectbox("ジオイドモデル", ["日本のジオイド2011", "ジオイド2024", "使用しない"], index=1)
# --- アンテナ高加算 ---
ANT_RTK2_H = 1.803          # D-RTK2 アンテナ高
ANT_RTK3_FIX = 0.105        # D-RTK3 固定オフセット
# D-RTK3 ポール高の選択肢（None は任意入力）
ANT_RTK3_POLES = {"myzox": 1.480, "Leica": 1.305, "任意": None}
ANT_RTK3_POLE_DEFAULT = 1.480  # 任意入力欄の初期値

def _pole_label(k):
    v = ANT_RTK3_POLES[k]
    return f"{v:.3f}m ({k})" if v is not None else "任意"

for _k, _v in {"ant_rtk2": True, "ant_rtk3": False, "ant_rtk3_fix": True, "ant_rtk3_pole": True, "ant_rtk3_pole_type": "myzox"}.items():
    if _k not in st.session_state: st.session_state[_k] = _v

def _on_ant_rtk2():
    # D-RTK2 と D-RTK3 は排他
    if st.session_state.ant_rtk2:
        st.session_state.ant_rtk3 = False

def _on_ant_rtk3():
    # D-RTK3 を選ぶと内訳の両方に自動でチェックが入る（後から個別に外せる）
    if st.session_state.ant_rtk3:
        st.session_state.ant_rtk2 = False
        st.session_state.ant_rtk3_fix = True
        st.session_state.ant_rtk3_pole = True

st.sidebar.markdown("**アンテナ高加算**")
st.sidebar.checkbox(f"D-RTK2 ({ANT_RTK2_H:.3f}m)", key="ant_rtk2", on_change=_on_ant_rtk2)
st.sidebar.checkbox("D-RTK3", key="ant_rtk3", on_change=_on_ant_rtk3)
_rtk3_on = st.session_state.ant_rtk3
_pole_type = st.session_state.ant_rtk3_pole_type
_pole_preset = ANT_RTK3_POLES.get(_pole_type)
_pole_now = _pole_preset if _pole_preset is not None else st.session_state.get("ant_rtk3_pole_val", ANT_RTK3_POLE_DEFAULT)
_ac1, _ac2 = st.sidebar.columns(2)
_ac1.checkbox(f"{ANT_RTK3_FIX:.3f}m", key="ant_rtk3_fix", disabled=not _rtk3_on)
_ac2.checkbox(f"{_pole_now:.3f}m", key="ant_rtk3_pole", disabled=not _rtk3_on)
# 【追加】ポール高の選択（myzox / Leica / 任意）
_pole_sel_on = _rtk3_on and st.session_state.ant_rtk3_pole
st.sidebar.radio("D-RTK3 ポール高", list(ANT_RTK3_POLES), format_func=_pole_label, key="ant_rtk3_pole_type", disabled=not _pole_sel_on)
_pole_free = st.sidebar.number_input("任意ポール高 (m)", value=ANT_RTK3_POLE_DEFAULT, min_value=0.0, step=0.001, format="%.3f", key="ant_rtk3_pole_val", disabled=not (_pole_sel_on and _pole_type == "任意"))
pole_h = _pole_preset if _pole_preset is not None else float(_pole_free)

_ant_parts, _ant_strs, _ant_name = [], [], ""
if st.session_state.ant_rtk2:
    _ant_parts, _ant_strs, _ant_name = [ANT_RTK2_H], [f"{ANT_RTK2_H:.3f}m"], "D-RTK2"
elif _rtk3_on:
    _ant_name = "D-RTK3"
    if st.session_state.ant_rtk3_fix:
        _ant_parts.append(ANT_RTK3_FIX); _ant_strs.append(f"{ANT_RTK3_FIX:.3f}m")
    if st.session_state.ant_rtk3_pole:
        _ant_parts.append(float(pole_h)); _ant_strs.append(f"{pole_h:.3f}m({_pole_type})")

_ant_on = bool(_ant_parts) and use_geoid != "使用しない"
offset_val = round(sum(_ant_parts), 4) if _ant_on else 0.0
if _ant_on:
    _inner = "+".join(_ant_strs)
    antenna_label = f"{_ant_name} ({_inner}={offset_val:.3f}m)" if len(_ant_parts) > 1 else f"{_ant_name} ({_inner})"
else:
    antenna_label = "なし"
st.sidebar.caption(f"加算アンテナ高: {antenna_label}")

# =============================================================================
# 【追加】設定変更時の自動再計算
#   系番号・ジオイドモデル・アンテナ高が計算時から変わっていたら、
#   現在の結果一覧（削除済みの行は除く）をそのまま新しい設定で計算し直す。
#   ・ファイル/手入力の点（_origin="xy"）: X,Y を基準に緯度経度を再計算
#   ・地図クリックの点（_origin="ll"）    : 緯度経度を基準に X,Y を再計算
# =============================================================================
calc_sig = (zone, use_geoid, offset_val, antenna_label)

def recalc_result(df):
    df = df.copy()
    origin = df["_origin"] if "_origin" in df.columns else pd.Series("xy", index=df.index)
    xy, ll = (origin != "ll").values, (origin == "ll").values
    if xy.any():
        _t = Transformer.from_crs(f"EPSG:{6668 + zone}", "EPSG:4326", always_xy=True)
        lons, lats = _t.transform(df.loc[xy, "Y"].astype(float).values, df.loc[xy, "X"].astype(float).values)
        df.loc[xy, "緯度"], df.loc[xy, "経度"] = lats, lons
    if ll.any():
        _t = Transformer.from_crs("EPSG:4326", f"EPSG:{6668 + zone}", always_xy=True)
        ys, xs = _t.transform(df.loc[ll, "経度"].astype(float).values, df.loc[ll, "緯度"].astype(float).values)
        df.loc[ll, "X"], df.loc[ll, "Y"] = np.round(xs, 4), np.round(ys, 4)
    ghs = np.array([get_geoid_height(la, lo, use_geoid) for la, lo in zip(df["緯度"].astype(float), df["経度"].astype(float))], dtype=float)
    df["ジオイド高"] = ghs
    df["楕円体高"] = df["標高H"].astype(float).values + ghs + offset_val
    df["適用モデル"], df["アンテナ高"] = use_geoid, antenna_label
    df["_origin"] = np.where(ll, "ll", "xy")
    return df

if "result" in st.session_state and st.session_state.get("result_sig") != calc_sig:
    _had_sig = "result_sig" in st.session_state
    st.session_state.result = recalc_result(st.session_state.result)
    st.session_state.result_sig = calc_sig
    if _had_sig and hasattr(st, "toast"): st.toast("設定の変更に合わせて再計算しました", icon="🔄")

map_type = st.sidebar.radio("背景地図", ["航空写真", "標準地図"])

st.sidebar.markdown("---")
st.sidebar.header("💾 成果品保存")
latlon_format = st.sidebar.radio("緯度経度の形式", ["10進法 (DD)", "60進法 (DMS)"], index=0, key="fmt_radio")

if "result" in st.session_state:
    res_data = st.session_state.result
    disp_csv = res_data.drop(columns=["_origin"], errors="ignore")
    if latlon_format == "60進法 (DMS)":
        disp_csv["緯度"] = disp_csv["緯度"].map(decimal_to_dms)
        disp_csv["経度"] = disp_csv["経度"].map(decimal_to_dms)
    else:
        # 【修正箇所】Excelでの表示切れを防ぐため、精度を .9f (小数点以下9桁) に変更
        for c in ["緯度", "経度"]: disp_csv[c] = disp_csv[c].map(lambda x: f"{x:.9f}")
    for c in ["ジオイド高", "楕円体高", "X", "Y", "標高H"]: disp_csv[c] = disp_csv[c].map(lambda x: f"{x:.4f}")
    # 【追加】アンテナ高を加算した結果がある場合は列名を「楕円体高+アンテナ高」に切り替え
    if (res_data["アンテナ高"] != "なし").any(): disp_csv = disp_csv.rename(columns={"楕円体高": "楕円体高+アンテナ高"})
    st.sidebar.download_button(label="📊 CSVを保存", data=disp_csv.to_csv(index=False).encode("utf-8-sig"), file_name=f"result_{int(time.time())}.csv", mime="text/csv", **w_full(st.sidebar.download_button))

st.sidebar.markdown("---")
st.sidebar.subheader("🌍 KML保存")
kml_export_type = st.sidebar.selectbox("KML出力対象", ["ポイントと図形の両方", "ポイントのみ", "図形のみ"], index=0)
kml_bytes = build_kml(st.session_state.get("result"), kml_export_type, st.session_state.saved_polygons)
st.sidebar.download_button(label="🌍 KMLを保存", data=kml_bytes, file_name=f"spatial_data_{int(time.time())}.kml", mime="application/vnd.google-earth.kml+xml", **w_full(st.sidebar.download_button))

# マーカー追加
st.sidebar.markdown("---")
st.sidebar.subheader("📍 マーカー追加")
_new_m = [m for m in st.session_state.map_markers if (round(m[0], 8), round(m[1], 8)) not in st.session_state.registered_marker_coords]
if _new_m and st.sidebar.button("➕ マーカーを変換リストに追加", type="primary"):
    _t_inv = Transformer.from_crs("EPSG:4326", f"EPSG:{6668 + zone}", always_xy=True)
    _ext = st.session_state.get("result", pd.DataFrame(columns=["点名", "X", "Y", "標高H", "緯度", "経度", "ジオイド高", "楕円体高", "適用モデル", "アンテナ高", "_origin"]))
    _rows = []
    for la, lo in _new_m:
        y_v, x_v = _t_inv.transform(lo, la)
        gh = get_geoid_height(la, lo, use_geoid)
        _rows.append({"点名": f"Click_{len(_ext)+len(_rows)+1}", "X": round(x_v, 4), "Y": round(y_v, 4), "標高H": 0.0, "緯度": la, "経度": lo, "ジオイド高": gh, "楕円体高": round(0.0 + gh + offset_val, 4), "適用モデル": use_geoid, "アンテナ高": antenna_label, "_origin": "ll"})
        st.session_state.registered_marker_coords.append((round(la, 8), round(lo, 8)))
    st.session_state.result = pd.concat([_ext, pd.DataFrame(_rows)], ignore_index=True)
    st.session_state.result_sig = calc_sig
    st.rerun()

# --- 4. メインコンテンツ ---
transformer = Transformer.from_crs(f"EPSG:{6668 + zone}", "EPSG:4326", always_xy=True)
tab1, tab2, tab3 = st.tabs(["📝 1点手入力変換", "📂 ファイル一括変換", "📖 操作マニュアル"])

def run_calc(input_df):
    if input_df.empty: return
    lons, lats = transformer.transform(input_df["Y"].values, input_df["X"].values)
    ghs = [get_geoid_height(la, lo, use_geoid) for la, lo in zip(lats, lons)]
    st.session_state.result = pd.DataFrame({"点名": input_df["点名"], "X": input_df["X"], "Y": input_df["Y"], "標高H": input_df["H"], "緯度": lats, "経度": lons, "ジオイド高": ghs, "楕円体高": input_df["H"].values + np.array(ghs) + offset_val, "適用モデル": use_geoid, "アンテナ高": antenna_label, "_origin": "xy"})
    st.session_state.result_sig = calc_sig
    st.rerun()

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    p_n, p_x, p_y, p_h = c1.text_input("点名", "Point_1"), c2.number_input("X座標", value=0.0, format="%.4f"), c3.number_input("Y座標", value=0.0, format="%.4f"), c4.number_input("標高 H", value=0.0, format="%.4f")
    if st.button("計算実行 (1点)", type="primary"): run_calc(pd.DataFrame([{"点名": p_n, "X": p_x, "Y": p_y, "H": p_h}]))

with tab2:
    up = st.file_uploader("CSV/SIMAアップロード", type=["csv", "sim"])
    if up and st.button("一括計算開始 🚀", type="primary"):
        try:
            if up.name.lower().endswith(".sim"):
                pts = []
                content = up.read().decode("shift-jis", errors="replace")
                for line in content.splitlines():
                    p = line.split(",")
                    if len(p) >= 6 and p[0] in ["A01", "C00", "C01"]: pts.append({"点名": p[1] if p[0].startswith("C") else p[2], "X": float(p[3]), "Y": float(p[4]), "H": float(p[5])})
                run_calc(pd.DataFrame(pts))
            else: run_calc(read_csv_auto(up))
        except Exception as e: st.error(f"エラー: {e}")

with tab3: st.markdown("### 📖 操作ガイド\n1. 設定を確認し計算を実行します。")

if "result" in st.session_state:
    st.divider()
    res_disp = st.session_state.result.drop(columns=["_origin"], errors="ignore")
    if latlon_format == "60進法 (DMS)":
        res_disp["緯度"], res_disp["経度"] = res_disp["緯度"].map(decimal_to_dms), res_disp["経度"].map(decimal_to_dms)
    else:
        # 【修正箇所】画面表示も一貫性を持たせるため .9f に変更
        res_disp["緯度"], res_disp["経度"] = res_disp["緯度"].map(lambda x: f"{x:.9f}"), res_disp["経度"].map(lambda x: f"{x:.9f}")
    for c in ["ジオイド高", "楕円体高", "X", "Y", "標高H"]: res_disp[c] = res_disp[c].map(lambda x: f"{x:.4f}")
    # 【追加】アンテナ高を加算した結果がある場合は列名を「楕円体高+アンテナ高」に切り替え
    if (st.session_state.result["アンテナ高"] != "なし").any(): res_disp = res_disp.rename(columns={"楕円体高": "楕円体高+アンテナ高"})
    # 【追加】結果一覧から不要な行を削除する機能（「削除」にチェック → 削除ボタン）
    if "del_ver" not in st.session_state: st.session_state.del_ver = 0
    res_print = res_disp.copy()  # 【追加】印刷用（「削除」列を含まない一覧）
    res_disp.insert(0, "削除", False)
    _editor = getattr(st, "data_editor", None) or st.experimental_data_editor
    _edited = _editor(res_disp, disabled=[c for c in res_disp.columns if c != "削除"], key=f"res_editor_{st.session_state.del_ver}", **w_full(_editor))
    _del_idx = _edited.index[_edited["削除"].astype(bool)]
    if st.button(f"🗑 チェックした結果を削除 ({len(_del_idx)}件)", key="del_rows_btn", disabled=len(_del_idx) == 0):
        _remain = st.session_state.result.drop(index=_del_idx).reset_index(drop=True)
        if _remain.empty: del st.session_state["result"]
        else: st.session_state.result = _remain
        st.session_state.del_ver += 1
        st.rerun()
    # 【追加】変換リストの印刷／マップの印刷（別々のボタン・別々の印刷物）
    render_print_buttons(
        build_print_html(res_print, {
            "系番号": f"第{zone}系",
            "緯度経度形式": latlon_format,
            "点数": f"{len(res_print)}点",
        }),
        build_map_print_html(st.session_state.result, st.session_state.saved_polygons, {
            "系番号": f"第{zone}系",
            "点数": f"{len(st.session_state.result)}点",
        }, "photo" if map_type == "航空写真" else "std"),
    )
    c_lat, c_lon, zoom = st.session_state.result["緯度"].mean(), st.session_state.result["経度"].mean(), 18
else:
    c_lat, c_lon, zoom = 37.7616, 140.4760, 14

# --- 5. マップ表示 ---
st.subheader("🗺 マッププレビュー")
t_url = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg" if map_type=="航空写真" else "OpenStreetMap"
m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom, tiles=t_url, attr="GSI/OSM")

if st.session_state.saved_polygons:
    folium.GeoJson({"type": "FeatureCollection", "features": st.session_state.saved_polygons}).add_to(m)

if "result" in st.session_state:
    for _, r in st.session_state.result.iterrows():
        folium.Marker(
            [r["緯度"], r["経度"]], 
            popup=str(r["点名"]),
            tooltip=folium.Tooltip(str(r["点名"]), permanent=True) 
        ).add_to(m)

Draw(export=False, draw_options={"circle": False, "rectangle": True}).add_to(m)
output = st_folium(m, width=1200, height=600, key="folium_map")

# マップ更新処理
last_active = output.get("last_active_drawing")
if last_active:
    g_type = last_active.get("geometry", {}).get("type", "")
    if g_type in ("Polygon", "LineString"):
        coords = last_active.get("geometry", {}).get("coordinates")
        if coords not in [f.get("geometry", {}).get("coordinates") for f in st.session_state.saved_polygons]:
            st.session_state.saved_polygons.append(last_active)
            st.rerun()
    elif g_type == "Point":
        coords = last_active.get("geometry", {}).get("coordinates", [])
        if len(coords) >= 2:
            p_key = (coords[1], coords[0])
            if p_key not in st.session_state.map_markers:
                st.session_state.map_markers.append(p_key)
                st.rerun()

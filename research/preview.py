"""Package the actual React studio and its public atlas for offline use."""

import argparse
import base64
import gzip
from html import escape
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from research.sources import ATLAS

WEB = Path(__file__).resolve().parents[1] / "apps/web"
ENTRY = """
import React from 'react'
import {createRoot} from 'react-dom/client'
import {Studio} from './src/app/dashboard/research/Studio'
const root=document.getElementById('spectra')
async function start(){
  const encoded=document.getElementById('atlas').textContent.trim()
  const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0))
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  const data=await new Response(stream).json()
  const fetcher=async(url:string)=>{
    if(url==='/status')return {full_index:false}
    const key=url.split('/').pop()
    if(!Object.hasOwn(data,key))throw new Error('Dataset unavailable in this build.')
    return data[key]
  }
  createRoot(root).render(<Studio fetcher={fetcher} offline/>)
}
start().catch(e=>{root.textContent='Unable to open the offline data. Use a modern browser with gzip stream support. '+e.message})
"""


def render(out, esbuild):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "app.js"
        subprocess.run(
            [
                esbuild,
                "--bundle",
                "--minify",
                "--loader=tsx",
                "--target=es2022",
                '--define:process.env.NODE_ENV="production"',
                "--outfile=" + str(path),
            ],
            input=ENTRY,
            text=True,
            cwd=WEB,
            check=True,
        )
        css = path.with_suffix(".css").read_text()
        js = path.read_text().replace("</script", r"<\/script")
    data = {p.stem: json.loads(p.read_bytes()) for p in ATLAS.glob("*.json")}
    data["portable"] = json.loads(gzip.decompress((ATLAS / "portable.json.gz").read_bytes()))
    packed = gzip.compress(
        json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), compresslevel=6, mtime=0
    )
    encoded = base64.b64encode(packed).decode()
    licenses = {
        k: WEB / "node_modules" / k / "LICENSE"
        for k in ("react", "react-dom", "scheduler", "lucide-react")
    }
    licenses["GF180MCU"] = Path(__file__).parent / "gf180/LICENSE"
    notices = "".join(
        f'<h3>{key}</h3><pre style="white-space:pre-wrap">{escape(p.read_text())}</pre>'
        for key, p in licenses.items()
    )
    out.write_text(
        f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>SPECTRA Lab · Semiconductor research studio</title>
<style>body{{margin:0;background:#f5f8fa;padding:clamp(12px,2.8vw,40px)}}{css}</style>
</head><body><main id="spectra">Opening the SPECTRA research atlas…</main>
<details style="font:12px system-ui;color:#456277"><summary>Third-party software and model deck notices</summary>{notices}</details>
<script type="application/octet-stream" id="atlas">{encoded}</script>
<script>{js}</script></body></html>"""
    )
    print(out, out.stat().st_size, "bytes", list(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument(
        "--esbuild",
        type=Path,
        default=shutil.which("esbuild"),
        required=not shutil.which("esbuild"),
    )
    args = p.parse_args()
    render(args.output, args.esbuild.resolve())

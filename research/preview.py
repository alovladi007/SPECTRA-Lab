"""Package the actual React studio and its public atlas for offline use."""

import argparse
import base64
import gzip
import hashlib
import lzma
from html import escape
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from research.sources import ATLAS

CODEC = Path(__file__).parent / "vendor/lzma"
WEB = Path(__file__).resolve().parents[1] / "apps/web"
ENTRY = """
import React from 'react'
import {createRoot} from 'react-dom/client'
import {Studio} from './src/app/dashboard/research/Studio'
const root=document.getElementById('spectra')
async function start(){
  const fetcher=async(url:string,_body?:unknown,signal?:AbortSignal)=>{
  signal?.throwIfAborted()
  if(url==='/status')return {full_index:false}
  const key=url.split('/').pop()
  const node=document.getElementById('atlas-'+key)
  if(!node)throw new Error('Dataset unavailable in this build.')
  const encoded=node.textContent.trim()
  const bytes=Uint8Array.fromBase64 ? Uint8Array.fromBase64(encoded) : (()=>{
    const raw=atob(encoded), packed=new Uint8Array(raw.length)
    for(let i=0;i<packed.length;i++)packed[i]=raw.charCodeAt(i)
    return packed
  })()

  const data=await unpack(bytes,signal)
  signal?.throwIfAborted()
  if(key!=='portable')return data
  const [ids,formula,sg,gap,diff,formation,shard,ordinal,composition]=data
  return ids.map((id,i)=>[
    'agm'+String(id).padStart(9,'0'),formula[i],composition[i].match(/[A-Z][a-z]?/g).join('-'),sg[i],
    gap[i]/10000,(gap[i]+diff[i])/10000,0,formation[i],shard[i],ordinal[i],composition[i]])
  }
  createRoot(root).render(<Studio fetcher={fetcher} offline/>)
}
start().catch(e=>{root.textContent='Unable to open the offline data. Use a modern browser. '+e.message})
"""


def columns(rows):
    """Lossless column packing. Reject new catalogs that cannot round trip."""
    result = []
    for (
        mid,
        name,
        elements,
        space,
        gap,
        direct,
        hull,
        formation,
        shard,
        ordinal,
        composition,
    ) in rows:
        integer = int(mid[3:])
        scaled = round(10000 * gap)
        extra = round(10000 * direct) - scaled
        if (
            mid != f"agm{integer:09}"
            or hull != 0
            or scaled / 10000 != gap
            or (scaled + extra) / 10000 != direct
            or elements != "-".join(re.findall("[A-Z][a-z]?", composition))
        ):
            raise ValueError("Unrepresentable portable record: " + mid)
        result.append((integer, name, space, scaled, extra, formation, shard, ordinal, composition))
    return list(zip(*result))


def decoder(compact):
    if not compact:
        return """
async function unpack(bytes,signal){
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  return new Response(stream).json()
}
"""
    source = (CODEC / "lzma-d.js").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "a2937e4e4e7b375050ac52ac1e18b96ba25c0d1c8de971b06a1fb3f639a9994e"
    ):
        raise ValueError("Unexpected offline decoder")
    return (
        "const codec={};(function(){\n"
        + source.decode()
        + "\n}).call(codec);"
        + """
// Limit simultaneous decoder allocations when a tab requests many blocks.
let pending=Promise.resolve()
async function unpack(bytes,signal){
  const task=pending.then(()=>new Promise((resolve,reject)=>{
    signal?.throwIfAborted()
    codec.LZMA.decompress(new Int8Array(bytes.buffer,bytes.byteOffset,bytes.byteLength),
      (value,error)=>error?reject(error):resolve(value))
  }))
  pending=task.then(()=>undefined,()=>undefined)
  return JSON.parse(await task)
}
"""
    )


def pack(value, compact):
    raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("ascii")
    if compact:
        result = lzma.compress(
            raw,
            format=lzma.FORMAT_ALONE,
            filters=[dict(id=lzma.FILTER_LZMA1, preset=6, dict_size=1 << 20)],
        )
        if lzma.decompress(result, format=lzma.FORMAT_ALONE) != raw:
            raise ValueError("Failed compact round trip")
        return result
    return gzip.compress(raw, compresslevel=7, mtime=0)


def render(out, esbuild, compact=False):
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
            input=decoder(compact) + ENTRY,
            text=True,
            cwd=WEB,
            check=True,
        )
        css = path.with_suffix(".css").read_text()
        js = path.read_text().replace("</script", r"<\/script")

    def chunk(key, value):
        packed = pack(value, compact)
        encoded = base64.b64encode(packed).decode()
        return f'<script type="application/octet-stream" id="atlas-{key}">{encoded}</script>'

    data = [chunk(p.stem, json.loads(p.read_bytes())) for p in sorted(ATLAS.glob("*.json"))]
    data.append(
        chunk(
            "portable",
            columns(json.loads(gzip.decompress((ATLAS / "portable.json.gz").read_bytes()))),
        )
    )
    encoded = "\n".join(data)
    licenses = {
        k: WEB / "node_modules" / k / "LICENSE"
        for k in ("react", "react-dom", "scheduler", "lucide-react")
    }
    licenses["GF180MCU"] = Path(__file__).parent / "gf180/LICENSE"
    if compact:
        licenses["LZMA-JS 2.3.2"] = CODEC / "LICENSE"
    notices = "".join(
        f'<h3>{key}</h3><pre style="white-space:pre-wrap">{escape(p.read_text())}</pre>'
        for key, p in licenses.items()
    )
    if (ATLAS / "sky130.zip").exists():
        with zipfile.ZipFile(ATLAS / "sky130.zip") as z:
            notices += "<h3>SKY130 raw data · processed by SPECTRA</h3>"
            for name in ("AUTHORS", "LICENSE"):
                notices += (
                    '<pre style="white-space:pre-wrap">' + escape(z.read(name).decode()) + "</pre>"
                )
    out.write_text(
        f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>SPECTRA Lab · Semiconductor research studio</title>
<style>body{{margin:0;background:#f5f8fa;padding:clamp(12px,2.8vw,40px)}}{css}</style>
</head><body><main id="spectra">Opening the SPECTRA research atlas…</main>
<details style="font:12px system-ui;color:#456277"><summary>Third-party software and model deck notices</summary>{notices}</details>
{encoded}
<script>{js}</script></body></html>"""
    )
    print(out, out.stat().st_size, "bytes", len(data), "independent data blocks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument(
        "--esbuild",
        type=Path,
        default=shutil.which("esbuild"),
        required=not shutil.which("esbuild"),
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Use the bundled lossless LZMA decoder for a smaller offline file",
    )
    args = p.parse_args()
    render(args.output, args.esbuild.resolve(), args.compact)

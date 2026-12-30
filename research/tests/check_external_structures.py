"""Verify two public provider responses through Materials search and crystal exports."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
from playwright.sync_api import expect, sync_playwright


def check_navigation(page, esbuild):
    """Delay real JARVIS cells in memory, including completion after abort."""
    web = Path(__file__).resolve().parents[2] / "apps/web"
    # Test only the materials view, with a deterministic fetcher independent of
    # network, mounted databases or service timing. All rows and cells are real.
    source = """
    import React from 'react'
    import {createRoot} from 'react-dom/client'
    import {MaterialExplorer} from './src/app/dashboard/research/MaterialExplorer'
    import data from '../../services/analysis/app/research/atlas/materials.json'
    import cells from '../../services/analysis/app/research/atlas/structures.json'
    const rows=data.rows.filter(r=>r.source==='bulk' && r.composition==='As1Ga1'
      && cells.some(c=>c.id===r.id))
    window.opened=[]
    const fetcher=async(url,body,signal)=>{
      if(url==='/materials/mounts')return {bulk:'ready',mp:'ready'}
      if(url==='/materials/search') {
        if(body.source==='mp')throw Error('Connection failed')
        return {rows,archive:data.sources.bulk,more:false}
      }
      const row=rows.find(r=>url.endsWith('/'+r.id))
      const cell=cells.find(c=>c.id===row.id)
      const value={...cell, source:data.sources.bulk.label,cell_digest:row.cell_digest}
      return new Promise(resolve=>{
        window.pending={signal, finish:()=>resolve(value)}
      })
    }
    createRoot(document.getElementById('test')).render(
      <MaterialExplorer data={data} structures={[]} offline={false} imports={[]}
        setImports={()=>{}} fetcher={fetcher} open={id=>window.opened.push(id)}/>
    )
    """
    bundle = subprocess.run(
        [
            str(esbuild.resolve()),
            "--bundle",
            "--loader=tsx",
            "--loader:.css=empty",
            "--target=es2022",
            '--define:process.env.NODE_ENV="production"',
        ],
        input=source,
        text=True,
        cwd=web,
        stdout=subprocess.PIPE,
        check=True,
    )
    page.set_content('<main id="test"></main>')
    page.add_script_tag(content=bundle.stdout)

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def start():
        click("View crystal structure")
        assert page.evaluate("window.pending.signal.aborted===false")

    def late():
        assert page.evaluate("window.pending.signal.aborted")
        page.evaluate(
            "async()=>{window.pending.finish(); await new Promise(requestAnimationFrame)}"
        )
        assert page.evaluate("window.opened") == []

    click("JVASP-1174")
    start()
    click("JVASP-8185")
    late()
    start()
    click("Source coverage")
    late()
    click("Compare calculations")
    start()
    page.evaluate("window.pending.finish()")
    page.wait_for_function("window.opened.length>0")
    assert page.evaluate("window.opened") == ["JVASP-8185"]
    page.get_by_label("Data source").select_option("mp")
    click("Search materials")
    expect(page.locator(".sp-material-results")).to_contain_text("Search failed")
    expect(page.locator(".sp-material-results")).not_to_contain_text("No matching records")
    print("Verified request cancellation, late completions and failed source messaging", flush=True)


def check(page, preview, paths):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(90000)
    page.goto(preview.resolve().as_uri())

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def download(name):
        with page.expect_download() as event:
            button(name).click()
        return json.loads(event.value.path().read_bytes())

    button("Materials search").click()
    button("Clear filters").click()
    summaries = page.locator(".sp-material-totals > div")
    expect(summaries.nth(2)).to_contain_text("37 shown", timeout=20000)
    button("Next results").click()
    expect(summaries.nth(2)).to_contain_text("No more rows")
    expect(summaries.nth(3)).to_contain_text("Not mounted")
    page.get_by_label("Data source").select_option("mp")
    button("Search materials").click()
    expect(page.locator(".sp-material-results")).to_contain_text("No searchable index")
    button("GaAs").click()
    expect(summaries.nth(2)).to_contain_text("No matches")
    button("External structures").click()
    page.get_by_label("External formula").fill("NGa")
    links = page.locator(".sp-work a")
    assert "GaN" in links.nth(0).get_attribute("href")
    assert "species(Ga,N)" in links.nth(1).get_attribute("href")
    file_input = page.get_by_label("OPTIMADE or AFLUX JSON")
    file_input.set_input_files([paths[0], paths[0]])
    expect(page.get_by_role("alert")).to_contain_text("same file twice", timeout=20000)
    file_input.set_input_files(paths)
    audit = download("Export import audit")
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    assert [f["fileHash"] for f in audit["files"]] == hashes
    assert {f["provider"] for f in audit["files"]} == {"nomad", "aflow"}
    assert all(any(r["accepted"] for r in f["rows"]) for f in audit["files"])
    file_input.set_input_files(
        {
            "name": "duplicate.json",
            "mimeType": "application/json",
            "buffer": rb'[{"id":"old","i\u0064":"new"}]',
        }
    )
    expect(page.get_by_role("alert")).to_contain_text("Duplicate JSON fields")
    assert download("Export import audit") == audit
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.get_by_label("Only matching formula").check()
    matched = download("Export import audit")
    assert matched["filter"] == "Ga1N1"
    entry = next(r for r in matched["files"][0]["rows"] if r["accepted"])
    expected_id = (
        "ext:" + matched["files"][0]["provider"] + ":" + hashes[0][:16] + ":" + entry["id"]
    )
    assert entry["lookupId"] == expected_id
    work = page.get_by_role("region", name="Imported structures")
    work.get_by_role("button", name=entry["formula"], exact=True).first.click()
    expect(page.locator(".sp-material-form input[list]")).to_have_value(entry["formula"])
    button("External structures").click()
    assert download("Export import audit") == audit
    button("Open cell " + entry["id"] + " from " + hashes[0][:16]).click()
    study = download("Export structure study")
    assert study["source"]["id"] == expected_id
    assert hashes[0] in study["source"]["credit"]
    assert len(study["source"]["cell"]["species"]) == entry["sites"]
    button("Materials search").click()
    button("External structures").click()
    assert download("Export import audit") == audit

    # Two independent files may contain the same provider and source ID.
    original = paths[0].read_bytes()
    file_input.set_input_files(
        [
            {"name": "first.json", "mimeType": "application/json", "buffer": original},
            {"name": "second.json", "mimeType": "application/json", "buffer": original + b"\n"},
        ]
    )
    second_hash = hashlib.sha256(original + b"\n").hexdigest()
    second = button("Open cell " + entry["id"] + " from " + second_hash[:16])
    expect(second).to_be_visible()
    second.click()
    other = download("Export structure study")
    assert other["source"]["id"] == expected_id.replace(hashes[0][:16], second_hash[:16])
    assert other["source"]["cell"] == study["source"]["cell"]
    button("Materials search").click()
    button("External structures").click()
    button("Clear imports").click()
    expect(work).to_have_count(0)
    button("Source coverage").click()
    button("External structures").click()
    expect(button("Export import audit")).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not errors, errors
    print("Verified", entry["id"], page.viewport_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("browser", type=Path)
    p.add_argument("preview", type=Path)
    p.add_argument("aflow_gan", type=Path)
    p.add_argument("nomad_gan", type=Path)
    p.add_argument("--esbuild", type=Path, help="Also exercise delayed mounted cell reads")
    args = p.parse_args()
    expect.set_options(timeout=30000)
    with sync_playwright() as mgr:
        browser = mgr.chromium.launch(
            executable_path=str(args.browser.resolve()), args=["--disable-dev-shm-usage"]
        )
        if args.esbuild:
            test = browser.new_page()
            check_navigation(test, args.esbuild)
            test.close()
        for width in (1280, 375):
            files = [args.aflow_gan, args.nomad_gan]
            page = browser.new_page(viewport={"width": width, "height": 850}, accept_downloads=True)
            check(page, args.preview, files if width > 400 else files[::-1])
            page.close()
        browser.close()

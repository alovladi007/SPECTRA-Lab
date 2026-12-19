"""Exercise the offline and remote paths with a tiny database and checkpoint."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import pytest
from research import restore_assets as assets
from research.weights import MODELS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(folder, name, data):
    parts = []
    for i in range(0,len(data),64):
        part = data[i:i+64]
        path = f"artifacts/{name}.{i}"
        dest = folder / path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(part)
        parts.append([path, len(part), sha(part)])
    return dict(name=name, size=len(data), sha256=sha(data), parts=parts)


def tiny(root):
    out = io.BytesIO()
    sqlite = b"tiny database"
    with tarfile.open(fileobj=out,mode="w:xz") as t:
        entry = tarfile.TarInfo("alexandria.sqlite")
        entry.size=len(sqlite)
        t.addfile(entry,io.BytesIO(sqlite))
    db=pack(root, "alexandria/index.tar.xz",out.getvalue())
    weights=pack(root,"qwen-1.5b/model.safetensors",bytes(range(256)))
    return dict(files=[db,weights],database={"alexandria.sqlite":[len(sqlite),sha(sqlite)]})


def test_verify_installed_and_reject_changed(tmp_path):
    m=tiny(tmp_path)
    dest=tmp_path/"output"
    assets.restore(m,dest,"all",assets.source(tmp_path,"unused",True))
    assets.restore(m,dest,"all",None,True)
    assert (dest/"pbe/alexandria.sqlite").read_bytes()==b"tiny database"
    model=dest/"base-medium/model.safetensors"
    assert model.read_bytes()==bytes(range(256))
    model.write_bytes(b"different")
    with pytest.raises(ValueError,match="Different file"):
        assets.restore(m,dest,"model",None)
    assert model.read_bytes()==b"different"


def test_resume_and_verify_all_parts(tmp_path):
    record=tiny(tmp_path)["files"][1]
    fetch=assets.source(tmp_path,"unused",True)
    dest=tmp_path/"checkpoint"
    second=record["parts"][1][0]
    def corrupt(name,size):
        return b"x"*size if name==second else fetch(name,size)
    with pytest.raises(ValueError,match="Bad part"):
        assets.assemble(record,dest,corrupt)
    assert not dest.exists()
    calls=[]
    def track(name,size):
        calls.append(name)
        return fetch(name,size)
    assets.assemble(record,dest,track)
    assert calls[0]==second and dest.read_bytes()==bytes(range(256))


def test_reject_wrong_total_and_forbid_path_escape(tmp_path):
    record=tiny(tmp_path)["files"][1]
    record["sha256"]="0"*64
    dest=tmp_path/"untrusted"
    with pytest.raises(ValueError,match="Final checksum"):
        assets.assemble(record,dest,assets.source(tmp_path,"unused",True))
    assert not dest.exists()
    with pytest.raises(ValueError,match="Unsafe path"):
        assets.path_under(tmp_path,"../untrusted")
    with pytest.raises(FileNotFoundError):
        assets.source(tmp_path,"unused",True)("missing",10)


def test_tar_member_allowlist(tmp_path):
    m=tiny(tmp_path)
    path=tmp_path/"archive"
    assets.assemble(m["files"][0],path,assets.source(tmp_path,"unused",True))
    with pytest.raises(ValueError,match="Unexpected archive member"):
        assets.unpack(path,tmp_path/"out",{})


def test_pinned_http(tmp_path,monkeypatch):
    seen=[]
    def fake(url,timeout):
        seen.append(url)
        return io.BytesIO(b"content")
    monkeypatch.setattr(assets,"urlopen",fake)
    assert assets.source(tmp_path,"f"*40,False)("artifacts/file",7)==b"content"
    assert seen==[f"https://raw.githubusercontent.com/{assets.REPOSITORY}/{'f'*40}/artifacts/file"]


def test_compatible_release():
    m=json.loads(assets.MANIFEST.read_bytes())
    release=json.loads(Path(assets.MANIFEST.with_name("release.json")).read_bytes())
    assert m["database"]["alexandria.sqlite"][1]==release["database_sha256"]
    for size in ("1.5B", "0.5B"):
        model = next(r for r in m["files"] if r["name"] == f"qwen-{size.lower()}/model.safetensors")
        assert model["sha256"] == MODELS[size][1]
    for item in m["files"]:
        assert sum(part[1] for part in item["parts"])==item["size"]
        assert len({p[0] for p in item["parts"]})==len(item["parts"])

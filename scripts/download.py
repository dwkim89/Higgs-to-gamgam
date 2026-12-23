"""Download samples into data/{data,signal,background}/. Re-runnable. Usage: download.py [data|signal|background ...]"""
import sys, pathlib, requests
from tqdm import tqdm
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from samples import all_samples

ROOT = pathlib.Path(__file__).resolve().parent.parent / "data"
only = set(sys.argv[1:])

for kind, name, url in all_samples():
    if only and kind not in only:
        continue
    out = ROOT / kind / f"{name}.root"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():  # only renamed from .part once complete
        print("skip", out.relative_to(ROOT.parent)); continue
    for attempt in range(5):  # CERN server stalls now and then
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                size = int(r.headers.get("content-length", 0))  # 0 if server sends chunked
                tmp = out.with_suffix(".part")
                with open(tmp, "wb") as f, tqdm(total=size or None, unit="B", unit_scale=True, desc=out.name) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk); bar.update(len(chunk))
                if size and tmp.stat().st_size != size:
                    raise IOError("incomplete download")
                tmp.rename(out)
                print("ok  ", out.relative_to(ROOT.parent), f"{out.stat().st_size/1e6:.1f} MB"); break
        except (requests.RequestException, IOError) as e:
            print(f"retry {attempt+1}/5 {out.name}: {e.__class__.__name__}")
    else:
        sys.exit(f"failed: {url}")

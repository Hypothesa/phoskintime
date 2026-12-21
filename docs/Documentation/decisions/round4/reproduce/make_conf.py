"""Write one run config from configs/config.toml: python make_conf.py <out.toml> <run_dir> key=value ..."""
import re, sys
from pathlib import Path
src = Path(__file__).resolve().parents[5] / "configs" / "config.toml".read_text(encoding="utf-8")
out, run_dir, *pairs = sys.argv[1:]
vals = {"output_dir": f'"{run_dir}"'}
for p in pairs:
    k, v = p.split("=", 1)
    vals[k] = v
for k, v in vals.items():
    src, n = re.subn(rf"(?m)^{k}\s*=.*$", f"{k} = {v}", src, count=1)
    if n != 1:
        raise SystemExit(f"key {k} not found once")
Path(out).write_text(src, encoding="utf-8")

"""Builds the public Hugging Face package, all but the weights, in a new folder:   python publish/build_public.py <folder>     uploads nothing
The weights are added by fetch_weights.sh."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT, OUT = Path(__file__).resolve().parents[1], Path(sys.argv[1]).resolve()
LEFT_OUT = ("replicate/tests/", "replicate/snapshot.sh", ".log")  # tests hold numbers from a dataset without a licence
assert not OUT.exists(), "give a folder that does not exist"
files = [f for f in subprocess.check_output(["git", "ls-files", "replicate", "results", "runs"], cwd=ROOT, text=True).split("\n") if f]
seen = {}


def tidy(text):
    text = text.replace("ishaangupta12-8tlt62", "ACCOUNT").replace(str(ROOT) + "/", "").replace("/home/user/inkling-mini-paint/", "")
    return re.sub(r"\b(run|ts)-[0-9a-f]{32}\b", lambda m: seen.setdefault(m[0], f"{m[1]}-{len(seen) + 1:02d}"), text)


for name in files:
    if any(x in name for x in LEFT_OUT) or name.startswith(("runs/sft", "runs/rl2-")):
        continue
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix in (".png", ".jpg"):
        shutil.copy(ROOT / name, target)
        continue
    text = tidy((ROOT / name).read_text())
    if name == "results/REPORT.md":  # about where the weights were kept while training
        head, cut, _ = text.partition("\nThe model itself is a training checkpoint on Fireworks")
        assert cut
        text = head
    target.write_text(text)
(OUT / "README.md").write_text((ROOT / "publish/README_HF.md").read_text())
(OUT / "third_party_licenses").mkdir()
shutil.copy(ROOT / "third_party/halo/LICENSE", OUT / "third_party_licenses/HALO-LICENSE.md")
shutil.copy(ROOT / "third_party/halo/APACHE-2.0.txt", OUT / "third_party_licenses/APACHE-2.0.txt")

# checks
text = {p: p.read_text() for p in OUT.rglob("*") if p.is_file() and p.suffix not in (".png", ".jpg")}
bad = re.compile(r"ishaan|8tlt62|\b(?:run|ts)-[0-9a-f]{20,}|/home/|/tmp/|/root/|claude\.ai|session_0|anthropic|fw_[A-Za-z0-9]{8,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_\w{20,}|[\w.]+@(?!whitecircle)[\w-]+\.(?:com|ai|org)|weights_in_this_repo", re.I)
for p, t in text.items():
    t = t.replace("https://github.com/ishaangupta-YB/inkling-mini-paint", "")  # the project's public address may be named
    for m in bad.finditer(t):
        raise SystemExit(f"PRIVATE? {p.relative_to(OUT)}: {t[max(0, m.start() - 40):m.end() + 40]!r}")
readme = text[OUT / "README.md"]
above, credit = readme.split("## Credits")
assert not re.search(r"blog|xikron|halo|63\.7", above, re.I), "credit above the last section"
for p, t in text.items():
    if p.suffix == ".md":
        for link in re.findall(r"\]\((?!https?:|#)([^)\s]+)\)", t):
            assert (p.parent / link).exists(), f"dead link in {p.name}: {link}"
assert not (OUT / "adapter_config.json").exists() and not list(OUT.glob("*.safetensors"))
print("ok:", sum(1 for p in OUT.rglob("*") if p.is_file()), "files,", round(sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6, 1), "MB; names replaced:", len(seen))

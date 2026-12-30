"""Reply -> program -> picture. `Painter` keeps the browser worker (render.js) alive; every method is thread-safe."""
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
FENCE = re.compile(r"```(?:javascript|js)?[ \t]*\n(.*?)```", re.S | re.I)
COMMENT = re.compile(r"/\*.*?\*/|(?<!:)//[^\n]*", re.S)
# What the system prompt offers. Anything else of the library is a mistake or a detour.
BRUSH = set("load seed push pop fill noFill bleed fillTexture set pick stroke noStroke strokeWeight line spline beginStroke segment endStroke "
            "circle rect polygon beginShape vertex endShape hatch setHatch noHatch noLoop field noField flowLine clip noClip arc rotate scale "
            "reDraw reBlend scaleBrushes colorCache refreshField noGravity gravity listFields box plot".split())  # fmt: skip
PAINTING = {"line", "spline", "endStroke", "circle", "rect", "polygon", "endShape", "flowLine", "arc", "plot"}
# Writing the words instead of painting the thing is the classic trick; the rest reaches outside the sheet.
BANNED = re.compile(r"(?<![\w.])(text|textSize|textFont|textAlign|textToPoints|loadImage|loadFont|loadStrings|loadJSON|createImg|createDiv|createP|createElement|createGraphics|fetch|eval|Function|importScripts|XMLHttpRequest|WebSocket)\s*\(|\b(document|localStorage|navigator|location)\s*\.")


@dataclass
class Painted:
    ok: bool
    why: str = ""
    code: str = ""
    png: str = ""  # path
    infra: bool = False  # our failure: leave this try out
    secs: float = 0.0

    def image(self):
        from PIL import Image

        return Image.open(io.BytesIO(Path(self.png).read_bytes())).convert("RGB")


def program(reply):
    """The longest fenced block, else the reply itself if it is a bare sketch, else None."""
    blocks = [b.strip() for b in FENCE.findall(reply)]
    if blocks:
        return max(blocks, key=len)
    bare = re.sub(r"<\|[^|]*\|>", "", reply).strip()
    return bare if re.match(r"(//|/\*|let |const |var |function |new p5)", bare) and "function setup" in bare and "```" not in bare else None


def fault(code):
    """Why a program is refused before it is run, or None."""
    bare = COMMENT.sub("", code)
    hit = BANNED.search(bare)
    if hit:
        return f"not allowed: {(hit.group(1) or hit.group(2))}"
    if not set(re.findall(r"\bbrush\s*\.\s*(\w+)\s*\(", bare)) & PAINTING:
        return "never paints with the brush"
    return None


def blank(image):
    from PIL import ImageStat

    return ImageStat.Stat(image.convert("L")).stddev[0] < 4.0 and max(ImageStat.Stat(image).stddev) < 6.0


class Painter:
    def __init__(self, folder, lanes=4, limit=60):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lanes, self.limit, self.lock, self.ids, self.open, self.process = lanes, limit, threading.Lock(), itertools.count(), {}, None

    def _start(self):
        env = {**os.environ, "LANES": str(self.lanes), "LIMIT_S": str(self.limit)}
        self.process = subprocess.Popen(["node", str(HERE / "render.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        threading.Thread(target=self._listen, args=(self.process,), daemon=True).start()

    def _listen(self, process):
        for line in process.stdout:
            answer = json.loads(line)
            with self.lock:
                future = self.open.pop(answer["id"], None)
            if future:
                future.set_result(answer)
        with self.lock:  # the worker is gone: whatever it held is our failure, not the painter's
            left, self.open = (self.open, {}) if self.process is process else ({}, self.open)
        for i, future in left.items():
            future.set_result({"id": i, "ok": False, "infra": True, "why": "renderer: worker ended", "secs": 0})

    def paint(self, reply, name=None):
        code = program(reply)
        if code is None:
            return Painted(False, "no program")
        why = fault(code)
        if why:
            return Painted(False, why, code)
        out = self.folder / f"{name or hashlib.sha1(code.encode()).hexdigest()[:16]}.png"
        if not out.exists():
            with self.lock:
                if self.process is None or self.process.poll() is not None:
                    self._start()
                i, future = next(self.ids), Future()
                self.open[i] = future
                self.process.stdin.write(json.dumps({"id": i, "code": code, "out": str(out)}) + "\n")
                self.process.stdin.flush()
            answer = future.result()
            if not answer["ok"]:
                return Painted(False, answer["why"], code, infra=answer["infra"], secs=answer["secs"])
        else:
            answer = {"secs": 0.0}
        done = Painted(True, "", code, str(out), secs=answer["secs"])
        if blank(done.image()):
            done.ok, done.why = False, "blank sheet"
        return done

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.kill()

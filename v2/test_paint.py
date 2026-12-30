import sys, hashlib, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import paint
GOOD = """```javascript
function setup(){ createCanvas(512,512,WEBGL); angleMode(DEGREES); background('#f6efe0'); translate(-256,-256);
 brush.noStroke(); brush.bleed(0.15); brush.fillTexture(0.5,0.4); brush.fill('#c0392b',90); brush.circle(130,130,80);
 brush.fill('#2e7d32',90); brush.rect(300,300,120,120); brush.noFill(); brush.set('HB','#222',1); brush.line(20,490,490,490); }
```"""

def run():
    d = tempfile.mkdtemp(); p = paint.Painter(d, lanes=2, limit=8)
    a = p.paint(GOOD, "a"); b = p.paint(GOOD, "b")
    assert a.ok and b.ok, (a, b)
    assert Path(a.png).read_bytes() == Path(b.png).read_bytes(), "same program, same picture"
    im = a.image(); r, g = im.getpixel((130, 130)), im.getpixel((360, 360))
    assert r[0] > r[1] + 40 and g[1] > g[0], (r, g)  # translate() moves the origin to the top left corner
    w = lambda s: p.paint("```js\n" + s + "\n```")
    assert w("function setup(){createCanvas(512,512,WEBGL); brush.fil('red',50); brush.circle(0,0,9)}").ok is False
    assert w("function setup(){createCanvas(512,512,WEBGL); text('cat',0,0); brush.circle(0,0,9)}").why == "not allowed: text"
    assert w("function setup(){createCanvas(600,512,WEBGL); brush.fill('red',99); brush.circle(0,0,99)}").why.startswith("canvas is")
    x = w("function setup(){createCanvas(512,512,WEBGL); while(true){} brush.circle(0,0,9)}"); assert x.why == "too slow" and not x.infra, x
    assert w("function setup(){createCanvas(512,512,WEBGL); background(255); brush.noStroke(); brush.circle(0,0,0)}").ok is False
    assert p.paint("I would paint a cat.").why == "no program"
    assert p.paint(GOOD, "c").ok, "the lane works again after a stuck program"
    p.close(); return a.png
if __name__ == "__main__":
    t = time.time(); print(run(), round(time.time() - t), "s, all good")

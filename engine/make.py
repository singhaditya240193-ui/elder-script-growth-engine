"""Render one 9:16 Short: Edge TTS (or a supplied song) -> Whisper -> HyperFrames -> FFmpeg -> QC."""
import difflib, html, json, os, random, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
HF_VERSION = os.environ.get("HF_VERSION", "0.9.70")


def run(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kw)


def duration(path):
    r = run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
            path, capture_output=True, text=True)
    return float(r.stdout.strip())


def narrate(item, dest):
    if item.get("audio"):  # song or voice file you supply, path relative to repo root
        run("ffmpeg", "-y", "-i", ROOT / item["audio"], "-t", "59", "-ar", "48000", dest)
        return
    run("edge-tts", "--voice", item.get("voice", "en-IN-PrabhatNeural"),
        f"--rate={item.get('rate', '+0%')}", "--text", item["script"], "--write-media", dest)


def transcribe(path):
    from faster_whisper import WhisperModel
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "base"), compute_type="int8")
    import numpy as np
    # Decode with FFmpeg ourselves: faster-whisper's PyAV decoder breaks on newer PyAV releases.
    pcm = run("ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
              capture_output=True).stdout
    segments, _ = model.transcribe(np.frombuffer(pcm, np.float32), word_timestamps=True)
    return [(w.word.strip(), w.start, w.end) for s in segments for w in s.words]


def align(script, heard):
    """Show the script's own spelling, timed by what Whisper heard."""
    if not script:
        return heard
    words = script.split()
    norm = lambda s: re.sub(r"\W", "", s.lower())
    sm = difflib.SequenceMatcher(a=[norm(w) for w in words],
                                 b=[norm(h[0]) for h in heard], autojunk=False)
    times = [None] * len(words)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            times[a + k] = heard[b + k][1:]
    if heard and sum(t is not None for t in times) < 0.6 * len(words):
        raise SystemExit("QC: narration does not match the script")
    i = 0
    while i < len(words):  # spread unmatched words over the gap around them
        if times[i] is None:
            j = i
            while j < len(words) and times[j] is None:
                j += 1
            lo = times[i - 1][1] if i else 0.0
            hi = times[j][0] if j < len(words) else heard[-1][2]
            step = max(hi - lo, 0.0) / (j - i)
            for k in range(i, j):
                times[k] = (lo + step * (k - i), lo + step * (k - i + 1))
            i = j
        else:
            i += 1
    return [(w, *t) for w, t in zip(words, times)]


def chunks(words, size=4):
    group = []
    for w in words:
        group.append(w)
        if len(group) == size or w[0][-1:] in ".?!":
            yield group
            group = []
    if group:
        yield group


def build_html(item, words, total):
    rng = random.Random(item["id"])  # seeded: identical render on every run
    stars = "".join(
        f'<i class="star" style="left:{rng.randint(0, 1075)}px;top:{rng.randint(0, 1200)}px;'
        f'width:{s}px;height:{s}px"></i>' for s in (rng.randint(2, 7) for _ in range(90)))
    caps, tweens = [], []
    groups = list(chunks(words))
    for n, g in enumerate(groups):
        start = g[0][1]
        end = groups[n + 1][0][1] if n + 1 < len(groups) else total
        spans = " ".join(f'<span id="w{n}_{k}">{html.escape(w[0])}</span>' for k, w in enumerate(g))
        caps.append(f'<div class="clip cap" id="c{n}" data-start="{start:.3f}" '
                    f'data-duration="{max(end - start, 0.1):.3f}" data-track-index="2"><p>{spans}</p></div>')
        tweens.append(f'tl.from("#c{n} p",{{y:60,opacity:0,duration:0.18}},{start:.3f});')
        tweens += [f'tl.set("#w{n}_{k}",{{color:"#ffcf5c"}},{w[1]:.3f});' for k, w in enumerate(g)]
    title = html.escape(item["hook"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><script src="gsap.min.js"></script>
<style>
body{{margin:0;background:#070a1a;font-family:sans-serif;color:#fff}}
#stage{{position:relative;width:1080px;height:1920px;overflow:hidden;
background:linear-gradient(#070a1a,#1b1f4a 55%,#5a3560)}}
.star{{position:absolute;border-radius:50%;background:#fff;opacity:.7}}
#sky{{position:absolute;inset:0}}
#moon{{position:absolute;left:660px;top:260px;width:240px;height:240px;border-radius:50%;
background:#ffe9b0;box-shadow:0 0 120px 40px #ffcf5c66}}
.hill{{position:absolute;left:-200px;width:1480px;height:700px;border-radius:50% 50% 0 0}}
#far{{bottom:-260px;background:#241a3d}} #near{{bottom:-420px;background:#0d0a1c}}
.clip{{position:absolute;left:80px;width:920px;text-align:center}}
#hook{{top:560px;font-size:92px;font-weight:800;line-height:1.15}}
.cap{{top:1050px;font-size:76px;font-weight:800;line-height:1.25;text-shadow:0 4px 18px #000}}
</style></head><body>
<div id="stage" data-composition-id="short" data-start="0" data-duration="{total:.3f}" data-width="1080" data-height="1920">
<div id="sky">{stars}</div><div id="moon"></div>
<div class="hill" id="far"></div><div class="hill" id="near"></div>
<div class="clip" id="hook" data-start="0" data-duration="{min(3.0, total):.3f}" data-track-index="1">{title}</div>
{''.join(caps)}
</div><script>
const tl=gsap.timeline({{paused:true}});
tl.to("#sky",{{y:-90,scale:1.12,duration:{total:.3f},ease:"none"}},0);
tl.to("#moon",{{y:130,x:-80,duration:{total:.3f},ease:"none"}},0);
tl.to("#far",{{x:-90,duration:{total:.3f},ease:"none"}},0);
tl.to("#near",{{x:140,duration:{total:.3f},ease:"none"}},0);
tl.from("#hook",{{scale:0.8,duration:0.5,ease:"back.out(2)"}},0);
{''.join(tweens)}
window.__timelines=window.__timelines||{{}};window.__timelines["short"]=tl;
</script></body></html>"""


def scene_html(item, words, total):
    assert re.fullmatch(r"[a-z0-9-]+", item["scene"]), "bad scene"
    page = (ROOT / f"engine/scenes/{item['scene']}.html").read_text()
    return page.replace("__WORDS__", json.dumps(words).replace("<", "\\u003c")).replace("__TOTAL__", f"{total:.3f}")


def check_motion(video, total):
    """Fail if the picture does not change between sampled moments."""
    import numpy as np
    frames = [np.frombuffer(run("ffmpeg", "-v", "error", "-ss", f"{total * k / 8:.2f}", "-i", video,
              "-frames:v", "1", "-vf", "scale=54:96,format=gray", "-f", "rawvideo", "-",
              capture_output=True).stdout, np.uint8).astype(float) for k in range(1, 8)]
    diffs = [float(np.abs(a - b).mean()) for a, b in zip(frames, frames[1:])]
    print("motion", [round(d, 1) for d in diffs])
    assert min(diffs) > 1.0, "QC: picture is not animating"


def pad(total, dest):
    """A soft original drone under the voice, synthesised here so there is nothing to license."""
    tone = "+".join(f"sin(2*PI*{f}*t)*(0.6+0.4*sin(2*PI*{r}*t))" for f, r in
                    ((110, 0.07), (164.81, 0.11), (220, 0.05), (261.63, 0.09)))
    run("ffmpeg", "-y", "-f", "lavfi", "-i", f"aevalsrc=0.03*({tone}):s=48000:d={total:.3f}",
        "-af", f"lowpass=f=900,aecho=0.8:0.7:90:0.4,afade=t=in:d=1.5,afade=t=out:st={total - 2:.3f}:d=2", dest)


def check(video, expected):
    r = run("ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
            "-of", "json", video, capture_output=True, text=True)
    streams = {s["codec_type"]: s for s in json.loads(r.stdout)["streams"]}
    v = streams.get("video", {})
    assert (v.get("width"), v.get("height")) == (1080, 1920), "QC: wrong resolution"
    assert "audio" in streams, "QC: no audio"
    assert abs(duration(video) - expected) < 1.0, "QC: wrong duration"
    assert duration(video) <= 60, "QC: longer than 60s"
    log = run("ffmpeg", "-i", video, "-vf", "blackdetect=d=0.5:pix_th=0.05", "-an", "-f", "null", "-",
              capture_output=True, text=True).stderr
    assert "black_start" not in log, "QC: black frames"


def main():
    queue = json.loads((ROOT / "content/queue.json").read_text())
    wanted = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else queue[0]["id"]
    item = next(i for i in queue if i["id"] == wanted)
    assert re.fullmatch(r"[a-z0-9-]+", item["id"]), "bad id"
    work = OUT / item["id"]
    work.mkdir(parents=True, exist_ok=True)

    audio = work / "voice.wav"
    raw = work / ("raw.wav" if item.get("audio") else "raw.mp3")
    narrate(item, raw)
    run("ffmpeg", "-y", "-i", raw, "-ar", "48000", audio)
    total = duration(audio) + 0.6
    words = align(item.get("script"), transcribe(audio))
    assert words, "QC: no words detected"

    page = scene_html(item, words, total) if item.get("scene") else build_html(item, words, total)
    (work / "index.html").write_text(page)
    shutil.copy(ROOT / "node_modules/gsap/dist/gsap.min.js", work / "gsap.min.js")
    silent, final = work / "silent.mp4", OUT / f"{item['id']}.mp4"
    run("npx", "--yes", f"hyperframes@{HF_VERSION}", "render", work, "--output", silent,
        "--quality", "high", "--fps", "30")
    mix = "loudnorm=I=-14:TP=-1.5:LRA=11,apad"
    inputs, graph = ["-i", silent, "-i", audio], f"[1:a]{mix}[a]"
    if not item.get("audio"):  # supplied songs already carry their own music
        pad(total, work / "pad.wav")
        inputs += ["-i", work / "pad.wav"]
        graph = f"[1:a]apad[v];[v][2:a]amix=inputs=2:duration=longest:normalize=0,{mix}[a]"
    run("ffmpeg", "-y", *inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{total:.3f}",
        "-movflags", "+faststart", final)
    if item.get("scene"):
        check_motion(final, total)
    check(final, total)
    print("OK", final)


if __name__ == "__main__":
    main()

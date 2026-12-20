#!/usr/bin/env python3
"""Собрать видеодемонстрацию (mp4, БЕЗ звука) из РЕАЛЬНОГО вывода команд проекта.

Оформление:
  * слайды (титул, архитектура, итоги): белый фон, красный текст; выделения — тёмно-синим;
  * остальное — окно терминала macOS (белое) с приглашением вида
    `antonpanochko@Macbook-conq ~/Documents/npu-compiler %`.

Предусловие: выполнен `make mnist` (или `make digits`), т. е. есть models/<set>_mlp.onnx и data/<set>/*.npud.
Нужны Pillow и ffmpeg.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 1280, 720, 10

WHITE, RED, NAVY = (255, 255, 255), (204, 0, 0), (0, 32, 96)
T_TEXT, T_OK, T_DIM = (30, 30, 30), (0, 110, 45), (120, 120, 120)

USER = "antonpanochko@Macbook-conq"
PROJECT = "npu-compiler"
USER_ROOT = f"/Users/antonpanochko/Documents/{PROJECT}"

FONT_DIRS = ("/usr/share/fonts/truetype/dejavu/", "/Library/Fonts/", "/System/Library/Fonts/Supplemental/")


def font(name, size):
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def MONO(s):
    return font("DejaVuSansMono.ttf", s)


def SANS(s):
    return font("DejaVuSans.ttf", s)


def SANS_B(s):
    return font("DejaVuSans-Bold.ttf", s)


_probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))


def fit_font(make, text, max_size, max_width, min_size=11):
    """Самый крупный шрифт, при котором текст помещается по ширине; иначе — ошибка."""
    for size in range(max_size, min_size - 1, -1):
        f = make(size)
        if _probe.textlength(text, font=f) <= max_width:
            return f
    raise SystemExit(f"text does not fit in {max_width}px even at {min_size}px: {text!r}")


def run(cmd, env_path=True):
    env = dict(os.environ)
    if env_path:
        env["PATH"] = os.path.join(ROOT, "target", "release") + os.pathsep + env["PATH"]
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.stdout.replace(ROOT, USER_ROOT).rstrip("\n").split("\n") if r.stdout.strip() else []


class Writer:
    def __init__(self, directory):
        self.dir, self.n = directory, 0

    def add(self, img, seconds):
        count = max(1, int(round(seconds * FPS)))
        path = os.path.join(self.dir, f"f_{self.n:05d}.png")
        img.save(path, compress_level=1)
        self.n += 1
        for _ in range(count - 1):
            os.link(path, os.path.join(self.dir, f"f_{self.n:05d}.png"))
            self.n += 1


# ------------------------------------------------------------------ слайды (белый фон, красный текст)


def title_slide(w, title, lines, seconds):
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    y = 190
    for t in title:
        d.text((90, y), t, font=fit_font(SANS_B, t, 46, W - 180), fill=RED)
        y += 64
    y += 24
    for t in lines:
        if t:
            d.text((92, y), t, font=fit_font(SANS, t, 26, W - 184), fill=RED)
        y += 42
    w.add(img, seconds)


def arch_slide(w, seconds):
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.text((60, 36), "Архитектура NPU-IV", font=SANS_B(34), fill=RED)

    def box(x, y, bw, bh, label, sub, color=RED):
        d.rounded_rectangle((x, y, x + bw, y + bh), 10, fill=WHITE, outline=color, width=3)
        pad = 24
        fl = fit_font(SANS_B, label, 20, bw - pad)
        fs = fit_font(SANS, sub, 15, bw - pad)
        d.text((x + bw / 2, y + bh / 2 - 13), label, font=fl, fill=color, anchor="mm")
        d.text((x + bw / 2, y + bh / 2 + 15), sub, font=fs, fill=color, anchor="mm")

    def arrow(points, label="", lpos=None, color=RED):
        import math

        d.line(points, fill=color, width=3, joint="curve")
        (x1, y1), (x2, y2) = points[-2], points[-1]
        a = math.atan2(y2 - y1, x2 - x1)
        for s in (-0.45, 0.45):
            d.line((x2, y2, x2 - 14 * math.cos(a + s), y2 - 14 * math.sin(a + s)), fill=color, width=3)
        if label:
            d.text(lpos, label, font=SANS(14), fill=color, anchor="mm")

    box(40, 300, 170, 90, "DRAM", "веса, вход, выход")
    box(270, 300, 150, 90, "DMA", "dma.ld / dma.st")
    box(480, 300, 180, 90, "SRAM", "scratchpad 256 КиБ")
    box(700, 150, 260, 90, "WLD + банки WB0/WB1", "ldw: тайл весов N×N int8")
    # систолический массив — главный элемент, выделен тёмно-синим
    d.rounded_rectangle((730, 330, 900, 500), 10, fill=WHITE, outline=NAVY, width=4)
    for i in range(5):
        for j in range(5):
            cx, cy = 755 + i * 30, 355 + j * 28
            d.rounded_rectangle((cx - 9, cy - 8, cx + 9, cy + 8), 3, fill=NAVY)
    lbl = "MXU: систолический массив N×N"
    d.text((815, 525), lbl, font=fit_font(SANS_B, lbl, 16, 300), fill=NAVY, anchor="mm")
    box(980, 330, 240, 80, "ACC", "int32, строки по N")
    box(980, 470, 240, 80, "VPU", "vbias vrelu vreq vepi")

    arrow([(210, 345), (270, 345)])
    arrow([(420, 345), (480, 345)])
    arrow([(620, 300), (620, 195), (700, 195)], "веса", (660, 177))
    arrow([(660, 365), (730, 395)], "активации", (688, 430))
    arrow([(815, 240), (815, 330)])
    arrow([(900, 400), (980, 370)])
    arrow([(1100, 410), (1100, 470)])
    arrow([(1100, 550), (1100, 610), (570, 610), (570, 390)], "результат: int8 активации / int32 логиты", (835, 592))
    w.add(img, seconds)


# ------------------------------------------------------------------ терминал macOS


def out_color(line):
    low = line.lower().strip()
    if "bit-exact" in low or low.startswith("test result: ok") or low.endswith(" ok"):
        return T_OK
    if "mismatch" in low or "wrong" in low or "failed" in low or low.startswith("error"):
        return RED
    if low.startswith(("accuracy", "cycles", "simulator vs")):
        return NAVY
    return T_TEXT


class Term:
    def __init__(self, size):
        self.f = MONO(size)
        self.cw = _probe.textlength("M", font=self.f)
        self.lh = size + 5
        self.left, self.top, self.bottom = 44, 66, H - 32
        self.cols = int((W - 2 * self.left) / self.cw)
        self.rows = int((self.bottom - self.top) / self.lh)

    def build(self, blocks, cur, typed, shown, trailing):
        """Список визуальных строк; каждая — список (текст, цвет)."""
        lines = []

        def command_lines(cwd, cmd, cursor):
            prompt = f"{USER} {cwd} % "
            chars = [(c, T_TEXT) for c in prompt] + [(c, NAVY) for c in cmd]
            if cursor:
                chars.append(("\u2588", (110, 110, 110)))
            for i in range(0, len(chars), self.cols):
                row, segs = chars[i : i + self.cols], []
                for ch, col in row:
                    if segs and segs[-1][1] == col:
                        segs[-1][0] += ch
                    else:
                        segs.append([ch, col])
                lines.append([tuple(s) for s in segs])

        for bi, b in enumerate(blocks):
            if bi > cur:
                break
            if bi < cur:
                command_lines(b["cwd"], b["cmd"], False)
                lines += [[(ln[: self.cols], out_color(ln))] for ln in b["out"]]
            else:
                command_lines(b["cwd"], b["cmd"][:typed], typed < len(b["cmd"]))
                if typed >= len(b["cmd"]):
                    lines += [[(ln[: self.cols], out_color(ln))] for ln in b["out"][:shown]]
        if trailing:
            command_lines(blocks[-1]["cwd"], "", True)
        return lines[-self.rows :]

    def frame(self, lines):
        img = Image.new("RGB", (W, H), WHITE)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((24, 18, W - 24, H - 18), 10, fill=WHITE, outline=(165, 165, 165), width=2)
        d.rounded_rectangle((25, 19, W - 25, 52), 9, fill=(236, 236, 236))
        d.rectangle((25, 40, W - 25, 52), fill=(236, 236, 236))
        d.line((25, 52, W - 25, 52), fill=(205, 205, 205))
        for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse((42 + i * 24, 29, 54 + i * 24, 41), fill=c)
        d.text((W // 2, 36), f"antonpanochko — {PROJECT} — -zsh", font=SANS(14), fill=T_DIM, anchor="mm")
        y = self.top
        for segs in lines:
            x = self.left
            for text, col in segs:
                d.text((x, y), text, font=self.f, fill=col)
                x += self.cw * len(text)
            y += self.lh
        return img


def terminal_scene(w, blocks, size=15):
    t = Term(size)
    w.add(t.frame(t.build(blocks, 0, 0, 0, False)), 0.6)
    for bi, b in enumerate(blocks):
        step = max(1, len(b["cmd"]) // 18)
        for k in range(step, len(b["cmd"]) + step, step):
            w.add(t.frame(t.build(blocks, bi, min(k, len(b["cmd"])), 0, False)), 0.1)
        w.add(t.frame(t.build(blocks, bi, len(b["cmd"]), 0, False)), 0.3)
        n = len(b["out"])
        rstep = max(1, n // 12)
        for k in range(rstep, n + rstep, rstep):
            w.add(t.frame(t.build(blocks, bi, len(b["cmd"]), min(k, n), False)), 0.1)
        w.add(t.frame(t.build(blocks, bi, len(b["cmd"]), n, False)), 0.5)
    total = sum(len(b["out"]) for b in blocks)
    w.add(t.frame(t.build(blocks, len(blocks) - 1, len(blocks[-1]["cmd"]), len(blocks[-1]["out"]), True)), max(3.0, min(9.0, 2.0 + 0.2 * total)))


def block(cmd, cwd=f"~/Documents/{PROJECT}", out=None):
    return {"cwd": cwd, "cmd": cmd, "out": run(cmd) if out is None else out}


def ls_columns(names, width=100):
    names = sorted(names)
    colw = max(map(len, names)) + 2
    cols = max(1, width // colw)
    rows = -(-len(names) // cols)
    lines = []
    for r in range(rows):
        lines.append("".join(names[c * rows + r].ljust(colw) for c in range(cols) if c * rows + r < len(names)).rstrip())
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="mnist", choices=["mnist", "digits"])
    ap.add_argument("--out", default="build/demo.mp4")
    ap.add_argument("--author", default="Паночко Антон Васильевич, P3211")
    a = ap.parse_args()

    s = a.set
    model, train, test = f"models/{s}_mlp.onnx", f"data/{s}/train.npud", f"data/{s}/test.npud"
    for p in (model, train, test, "target/release/npu"):
        if not os.path.exists(os.path.join(ROOT, p)):
            sys.exit(f"missing {p}: run `make {s}` first")
    batch = 64 if s == "mnist" else 16

    top = sorted({p.split("/")[0] for p in run("git ls-files", env_path=False)})
    work = tempfile.mkdtemp(prefix="npu-video-")
    w = Writer(work)
    try:
        title_slide(
            w,
            ["NPU: компилятор тензорных программ", "и цикл-точный симулятор AI-ускорителя"],
            ["Rust · собственная ISA · systolic array · иерархия памяти", "ONNX → IR → int8 → fusion + tiling → программа NPU", "", a.author],
            4.0,
        )
        arch_slide(w, 7.0)

        # установка: архив скачан в ~/Downloads, проект перенесён в ~/Documents
        terminal_scene(
            w,
            [
                block("cd ~/Downloads", cwd="~", out=[]),
                block(f"unzip -q {PROJECT}.zip -d ~/Documents", cwd="~/Downloads", out=[]),
                block(f"cd ~/Documents/{PROJECT}", cwd="~/Downloads", out=[]),
                block("ls", out=ls_columns(top)),
            ],
        )
        terminal_scene(
            w,
            [
                block("cargo build --release"),
                block('export PATH="$PWD/target/release:$PATH"', out=[]),
            ],
        )
        # ассемблер, загрузчик, трасса
        terminal_scene(
            w,
            [block("npu asm examples/tile.s -o /tmp/tile.npub"), block("npu run /tmp/tile.npub --trace --dump i8")],
            size=14,
        )
        # компилятор
        terminal_scene(
            w,
            [
                block(f"npu compile {model} --calib {train} --batch {batch} -o /tmp/{s}.npub --asm /tmp/{s}.s"),
                block(f"head -n 18 /tmp/{s}.s | cut -c1-131"),
            ],
            size=14,
        )
        # сверка с CPU и отчёт
        eval_cmd = f"npu eval {model} --calib {train} --data {test} --batch {batch}"
        full = run(eval_cmd)
        k = next(i for i, ln in enumerate(full) if ln.startswith("--- performance"))
        terminal_scene(w, [block(f"{eval_cmd} | head -n {k - 1}", out=full[: k - 1])])
        terminal_scene(w, [block(f"{eval_cmd} | tail -n {len(full) - k}", out=full[k:])], size=15)
        # оптимизации
        terminal_scene(w, [block(f"npu compare {model} --calib {train} --batch {batch}")])
        # распознавание
        count, dsize = (2, 12) if s == "mnist" else (3, 15)
        terminal_scene(w, [block(f"npu demo {model} --calib {train} --data {test} --count {count}")], size=dsize)
        # тесты
        terminal_scene(w, [block('cargo test --release 2>&1 | grep -E "^(running|test result)"')])

        title_slide(
            w,
            ["Итоги"],
            [
                "✔ ISA со спецификацией, ассемблер и загрузчик программ",
                "✔ цикл-точный симулятор: такты, загрузка блоков, трафик памяти",
                "✔ компилятор: ONNX → IR → int8 → fusion + tiling + double buffering",
                "✔ симулятор совпадает с эталоном на CPU бит в бит",
                "✔ тесты, CI, документация",
            ],
            6.0,
        )

        out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(work, "f_%05d.png"),
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", out_path],
            check=True,
        )
        print(f"{out_path}: {w.n / FPS:.1f} s, {os.path.getsize(out_path) / 1e6:.1f} MB")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()

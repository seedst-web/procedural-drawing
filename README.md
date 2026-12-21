# procedural-drawing

Draw a photograph in six traditional media — pencil, charcoal, oil, pastel, watercolour and ink wash (sumi) — with plain Python.
No image-generation model is involved: every picture is built stroke by stroke by procedural code (NumPy / SciPy / Pillow), so the same command always gives the same picture.

It is packaged as an agent skill for Claude (Claude Code): the agent looks at the photograph, chooses the settings, draws, and checks the result. The drawing itself is an ordinary command-line program, so it can be run by hand or driven by any other tool that can run Python.

![An apple: the photograph, then pencil, charcoal, oil, pastel, watercolour, ink](samples/apple-six-media.jpg)
![A waterfall in six media](samples/waterfall-six-media.jpg)
![An owl in six media](samples/owl-six-media.jpg)

Left to right: the photograph, pencil, charcoal, oil, pastel, watercolour, ink wash. The photographs are CC0 (see [samples/SOURCES.md](samples/SOURCES.md)).

## What it is, and what it is not

- It is a **simulation of how each medium is handled** — hatching that stops where the tone is reached, charcoal rubbed and lifted, loaded brushes, washes with edges and blooms, ink that bleeds — applied to the tones and colours of a photograph. Think of it as an elaborate filter, not as a replacement for a hand drawing.
- It needs a photograph (or an array you compute yourself). It cannot draw from a text prompt.
- Some subjects suit some media better than others; the table in `SKILL.md` says which, and what is still weak.

## Requirements

Python 3.12 with NumPy, SciPy and Pillow (`scripts/requirements.txt`).

```bash
uv venv ~/.venvs/paint --python 3.12
uv pip install --python ~/.venvs/paint/bin/python -r scripts/requirements.txt
```

(The instructions in `SKILL.md` use this virtual environment. Any environment with the three packages will do.)

## Try it

From the root of this repository:

```bash
PY=~/.venvs/paint/bin/python
# look at how the photograph is read (writes out/apple_analysis.jpg and draws nothing)
$PY scripts/draw.py samples/apple.jpg --preview --out out --name apple --crop 0.25,0,0.917,1 --view close --focus 0.50,0.52,0.65 --bg paper --bg-tol 0.16
# draw it in all six media (a few minutes; writes out/apple_<medium>.png)
$PY scripts/draw.py samples/apple.jpg --media all --out out --name apple --crop 0.25,0,0.917,1 --view close --focus 0.50,0.52,0.65 --bg paper --bg-tol 0.16
# set the photograph and the six drawings side by side (writes out/apple_sheet.jpg)
$PY scripts/look.py out apple
```

`scripts/draw.py --help` lists every argument. What to choose for a given photograph — crop, close or distant view, where the centre of interest is, where the eyes are — is explained in `SKILL.md` and `references/photo-and-scene.md`.

## Use it as a Claude skill

Clone the repository into your skills folder under the name `procedural-drawing`:

```bash
git clone <this repository> ~/.claude/skills/procedural-drawing
```

Then ask Claude Code to draw a photograph "as a pencil drawing", "in watercolour", and so on. The instructions in `SKILL.md` assume that location.

With other assistants, point them at `SKILL.md` and let them run `scripts/draw.py`; nothing in the code depends on Claude.

## What is in the repository

- `SKILL.md` — how to work with it, step by step (in Japanese)
- `references/` — how to choose the settings for a photograph, the rules the drawings follow, and a checklist to go through before showing a drawing (in Japanese)
- `scripts/draw.py`, `scripts/look.py`, `scripts/paintkit/` — the drawing code
- `examples/` — a hand-tuned apple drawn from a computed scene (`examples/apple/`, frozen: its output matches `EXPECTED.md5`), and a minimal example of drawing from arrays
- `samples/` — a CC0 photograph to try, and three sheets of results

## Notes

- **The instructions are in Japanese** (`SKILL.md` and `references/`).
- **How it was made.** The code and the notes were written with Claude (Anthropic's AI assistant) under the author's direction, over many rounds of looking at the drawings and correcting them. The pictures themselves are not AI-generated: they are computed by the code in this repository.
- **Use your own photographs**, or ones whose licence allows what you intend to do with the result. A drawing made from a photograph is a derivative of that photograph.

## License

MIT — see [LICENSE](LICENSE). The sample photographs are CC0 (see [samples/SOURCES.md](samples/SOURCES.md)).

---

## 日本語の概要

写真を、鉛筆・木炭・油彩・パステル・水彩・水墨画の 6 画材で描く Python のコードと、それを Claude（Claude Code）から使うためのスキルです。

- 画像生成の AI は使いません。線や筆跡を 1 本ずつ置く計算で描くので、同じコマンドなら同じ絵になります。
- 位置づけは、画材の描き方のシミュレーション（手の込んだフィルター）です。人の手のデッサンの代わりにはなりません。
- 写真（または自分で計算した配列）が必要です。言葉だけから絵は描けません。
- 使い方は `SKILL.md`、描き方の決まりと画材ごとの作りは `references/` にあります（どちらも日本語）。
- 必要なものは Python 3.12 と NumPy・SciPy・Pillow です。上の「Try it」のコマンドで、同梱のりんごの写真（CC0）を 6 画材で描けます。
- Claude のスキルとして使う時は、このリポジトリを `~/.claude/skills/procedural-drawing` に置きます。
- コードと説明書きは、作者の指示と確認のもとで、Claude（Anthropic の AI アシスタント）が書きました。描かれる絵は AI の生成物ではなく、このリポジトリのコードが計算したものです。
- ライセンスは MIT です。見本の写真は CC0 です（`samples/SOURCES.md`）。

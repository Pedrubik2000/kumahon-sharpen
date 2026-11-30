# kumahon-sharpen

A small program for your PC that redraws low-resolution manga pages at twice their size for the
[kumahon](https://github.com/Pedrubik2000/kumahon) reader. The tablet or phone sends a page, the PC's graphics card
redraws it, the sharp page comes back. A page that takes 16-19 s on a tablet takes about 1-4 s on a PC.

Tested on Windows 11 with an AMD RX 6600 only. Linux and macOS should work (ncnn and ONNX Runtime run there) but
nobody has tried, and the "PC is in use" limit below is Windows only.

## Install

Python 3.10 or newer (made with 3.13).

```
git clone https://github.com/Pedrubik2000/kumahon-sharpen
cd kumahon-sharpen
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python server.py
```

The first start writes `token.txt` (a short code) and prints it:

```
kumahon-sharpen on port 8805; token: <the code>
```

Allow port 8805 in the PC's firewall for your home network only.

## In kumahon

Reader settings > Reading > Page > **Sharper pages** on, then:

- **A PC does the work**: the PC's address and port, e.g. `192.168.1.10:8805`
- **Its code**: the text of `token.txt`

With an address set, pages of any width are redrawn (without a PC only small pages are, to keep the tablet cool)
and a third model, MangaJaNai, appears in the model row. When the PC does not answer, the page stays as it was
and kumahon asks again the next time that page is shown.

## Models

| name in the app | model | notes |
|---|---|---|
| Best | Real-CUGAN 2x | the clearest letters; "Also clean up the dirt" = its noise-removal version |
| Fast | waifu2x upconv7 2x | about half the wait, softer lines |
| MangaJaNai | MangaJaNai V1 2x | for black-and-white scans, keeps dot patterns; slower |

Real-CUGAN and waifu2x are in `models/` (ncnn, Vulkan). MangaJaNai is **not** in this repo: its ONNX files
(420 MB) are fetched from [its own release](https://github.com/the-database/MangaJaNai/releases) the first time a
page asks for it, and run with ONNX Runtime (DirectML on Windows). MangaJaNai returns grey whatever it gets, so a
colour page (a cover) that asks for it goes to IllustrationJaNai V3 instead (70 MB, also fetched on first use;
slower: about 20 s for a 790 x 1108 page on an RX 6600 while the PC is in use).

## While someone uses the PC

One page at a time, on one thread, at below-normal priority. When the PC had keyboard or mouse input in the last
15 minutes, or a full-screen program runs, it works only a quarter of the time (`--share 0.25`), so a game keeps
the graphics card. When the PC is idle it runs at full speed.

## Options

```
python server.py [--port 8805] [--host 0.0.0.0] [--share 0.25] [--cpu] [--log file] [--levels 1,0.72,251]
```

- `--share 1` never slows down; `--share 0.1` is gentler on a game.
- `--cpu` never uses the graphics card (slow).
- `--log file` for a start without a console (`pythonw` on Windows, e.g. from a logon task).
- `--levels black,gamma,white`: black-and-white pages get these levels before MangaJaNai (as in an image editor;
  a gamma under 1 darkens the middle greys), which gives it firmer lines to work from. `--levels 0,1,255` = off.
  The other models and colour pages are not touched.

## Safety

It is an open port that decodes images, so: keep it on your home network or a VPN (Tailscale), never on the
internet. Every request needs the code from `token.txt`. Pages over 30 MB or 12 megapixels are refused. The
connection is plain HTTP: the code and the pages are not encrypted on the way.

## The API

```
GET  /health                 -> {"ok": true, "models": [...], "playing": false, "waiting": 0}
POST /sharpen?model=<name>   body = one image (jpeg, png, webp) -> the page at 2x as JPEG
     model = cugan | cugan-clean | waifu2x | waifu2x-clean | mangajanai
     optional header X-Text-Boxes: x0,y0,x1,y1;x0,y0,x1,y1;...   (fractions of the page, 0 to 1)
```

Both need the header `X-Token: <the code>`.

**Text boxes** (only with `mangajanai`, black-and-white pages): MangaJaNai keeps dot patterns but draws rough
letters, Real-CUGAN draws clean letters but smears dot patterns. When kumahon knows where the text is (its OCR), it
sends the boxes: the helper then redraws the boxes with Real-CUGAN and the rest with MangaJaNai, and first frees
the rest from JPEG noise (a 3x3 median), which makes the dots come out as a regular screen. Without boxes nothing
is filtered, because the filter would hurt small letters.

## Licences

This program: MIT (see `LICENSE`). What it uses:

- [ncnn](https://github.com/Tencent/ncnn): BSD 3-Clause
- [Real-CUGAN](https://github.com/bilibili/ailab/tree/main/Real-CUGAN) models: MIT
- [waifu2x](https://github.com/nagadomi/waifu2x) models: MIT
- [MangaJaNai](https://github.com/the-database/MangaJaNai) and IllustrationJaNai models: Creative Commons, non-commercial (see their repo); fetched by you, never bundled here
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT

"""kumahon-sharpen: a PC redraws manga pages at twice their size for the kumahon reader.

    python server.py [--port 8805] [--host 0.0.0.0] [--share 0.25] [--cpu] [--log file]

GET  /health                 -> {"ok": true, "models": [...], "playing": false}
POST /sharpen?model=<name>   body = one image (jpeg, png, webp)  -> the page at 2x as JPEG
     header X-Token: the text in token.txt (made at the first start)

Models: cugan, cugan-clean (Real-CUGAN, with noise removal), waifu2x, waifu2x-clean, mangajanai.
One worker thread owns the graphics card: requests are served one after another.
"""
import argparse
import ctypes
import io
import json
import queue
import secrets
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
MAX_BODY = 30 * 1024 * 1024
MAX_PIXELS = 12_000_000
IDLE_S = 15 * 60

# name -> (files without extension, input blob, output blob, context a tile needs)
NCNN = {
    'cugan': ('realcugan/up2x-no-denoise', 'in0', 'out0', 18),
    'cugan-clean': ('realcugan/up2x-denoise3x', 'in0', 'out0', 18),
    'waifu2x': ('waifu2x/scale2.0x_model', 'Input1', 'Eltwise4', 7),
    'waifu2x-clean': ('waifu2x/noise2_scale2.0x_model', 'Input1', 'Eltwise4', 7),
}
# MangaJaNai (CC BY-NC 4.0, the-database): one model per page height, fetched from its own release on first use.
JANAI_URL = 'https://github.com/the-database/MangaJaNai/releases/download/1.0.0/MangaJaNai_V1_ONNX.7z'
JANAI_HEIGHTS = {1200: '70k', 1300: '75k', 1400: '70k', 1500: '90k', 1600: '90k', 1920: '70k', 2048: '95k'}
# MangaJaNai is for black-and-white pages and returns grey whatever it gets: a colour page (a cover) goes to
# IllustrationJaNai V3 instead (same authors, CC BY-NC-SA 4.0), also fetched on first use. The small SPAN model:
# the FDAT ones need a Pad on bfloat16 that ONNX Runtime 1.24 does not have.
ILLU_URL = 'https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3denoise_onnx.zip'
ILLU_FILE = '2x_IllustrationJaNai_V3denoise_SPAN_S_30k_fp16_1x3xHxW_dyn-HW_strong_fp16_op23.onnx'

# Levels before MangaJaNai on black-and-white pages (black point, gamma, white point as in an image editor: a gamma
# under 1 darkens the middle greys). Scans are often a little washed out and the model draws cleaner lines from
# firmer blacks. Values chosen on one volume; --levels changes them, --levels 0,1,255 turns it off.
LEVELS = (1, 0.72, 251)


def levels_table(black: float, gamma: float, white: float) -> np.ndarray:
    x = np.clip((np.arange(256) - black) / max(white - black, 1), 0, 1)
    return (x ** (1 / gamma) * 255 + 0.5).astype(np.uint8)


def is_colour(page: np.ndarray) -> bool:
    """More than a tenth of the pixels (looked at on a small copy) have a colour: the rule Komelia uses."""
    step = max(1, min(page.shape[:2]) // 64)
    small = page[::step, ::step].astype(np.int16)
    return ((small.max(axis=2) - small.min(axis=2)) >= 20).mean() > 0.1


def someone_plays() -> bool:
    """True when the PC is in use: input in the last 15 minutes or a full-screen program. Windows only."""
    if sys.platform != 'win32':
        return False
    try:
        class LastInput(ctypes.Structure):
            _fields_ = [('cbSize', ctypes.c_uint), ('dwTime', ctypes.c_uint)]
        li = LastInput(ctypes.sizeof(LastInput), 0)
        state = ctypes.c_int(0)
        ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li)):
            return True
        idle = ((ctypes.windll.kernel32.GetTickCount() - li.dwTime) & 0xFFFFFFFF) / 1000
        # 2 busy, 3 a full-screen Direct3D program, 4 presentation mode
        return idle < IDLE_S or state.value in (2, 3, 4)
    except Exception:
        return True


class Worker:
    """Everything that touches a model runs on this one thread (ncnn hangs when a second thread uses a loaded net)."""

    def __init__(self, share: float, cpu: bool):
        self.share, self.cpu = share, cpu
        self.jobs: queue.Queue = queue.Queue(maxsize=8)
        self.ncnn_nets = {}
        self.janai = {}
        self.playing = False
        threading.Thread(target=self.run, name='sharpen', daemon=True).start()

    def submit(self, model: str, data: bytes) -> bytes:
        done = threading.Event()
        box = {}
        self.jobs.put((model, data, box, done), timeout=10)
        if not done.wait(600):  # a stuck graphics driver must not hold this request for ever
            raise TimeoutError('no answer from the worker in 10 minutes')
        if 'error' in box:
            raise box['error']
        return box['jpeg']

    def run(self):
        while True:
            model, data, box, done = self.jobs.get()
            try:
                box['jpeg'] = self.sharpen(model, data)
            except Exception as e:  # the thread must live on
                box['error'] = e
            done.set()

    def rest(self, worked: float):
        """Between two tiles: when someone uses the PC, work only `share` of the time."""
        self.playing = someone_plays()
        if self.playing and 0 < self.share < 1:
            time.sleep(min(worked * (1 / self.share - 1), 2.0))

    def sharpen(self, model: str, data: bytes) -> bytes:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise ValueError('page too large')
        if image.mode in ('RGBA', 'LA', 'P'):  # the models know no transparency: on white, as paper
            rgba = image.convert('RGBA')
            image = Image.new('RGB', rgba.size, 'white')
            image.paste(rgba, mask=rgba.split()[3])
        page = np.asarray(image.convert('RGB'))
        start = time.time()
        out = self.janai_page(page) if model == 'mangajanai' else self.ncnn_page(model, page)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, 'JPEG', quality=95)
        print(f'{time.strftime("%H:%M:%S")} {model} {page.shape[1]}x{page.shape[0]} {time.time() - start:.1f} s'
              f'{" (limited: the PC is in use)" if self.playing else ""}', flush=True)
        return buf.getvalue()

    # --- Real-CUGAN and waifu2x: ncnn, Vulkan when there is a graphics card ---

    def ncnn_page(self, model: str, page: np.ndarray) -> np.ndarray:
        import ncnn
        base, in_blob, out_blob, pad = NCNN[model]
        net = self.ncnn_nets.get(model)
        if net is None:
            net = ncnn.Net()
            gpu = not self.cpu and ncnn.get_gpu_count() > 0
            net.opt.use_vulkan_compute = gpu
            net.opt.use_fp16_packed = True
            net.opt.use_fp16_storage = gpu
            net.opt.use_fp16_arithmetic = False
            if net.load_param(str(MODELS / (base + '.param'))) != 0 or net.load_model(str(MODELS / (base + '.bin'))) != 0:
                raise RuntimeError(f'model files of {model} not found')
            self.ncnn_nets[model] = net
        h, w, _ = page.shape
        tile = 400
        # mirrored context all round, and an even size for every tile: the net then returns exactly the tile at 2x
        src = np.pad(page, ((pad, pad + 1), (pad, pad + 1), (0, 0)), mode='reflect')
        out = np.zeros((h * 2, w * 2, 3), np.uint8)
        for y in range(0, h, tile):
            th = min(tile, h - y)
            for x in range(0, w, tile):
                tw = min(tile, w - x)
                t = time.time()
                part = src[y:y + th + th % 2 + 2 * pad, x:x + tw + tw % 2 + 2 * pad]
                a = np.ascontiguousarray(part.transpose(2, 0, 1), dtype=np.float32) / 255.0
                ex = net.create_extractor()
                ex.input(in_blob, ncnn.Mat(a))
                ret, res = ex.extract(out_blob)
                if ret != 0:
                    raise RuntimeError(f'tile {x},{y} failed ({ret})')
                r = np.array(res)[:, :th * 2, :tw * 2]
                out[y * 2:(y + th) * 2, x * 2:(x + tw) * 2] = np.clip(r.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                self.rest(time.time() - t)
        return out

    # --- MangaJaNai: ONNX (DirectML on Windows when onnxruntime-directml is installed, else what onnxruntime has) ---

    def janai_session(self, height: int):
        import onnxruntime as ort
        p = min(JANAI_HEIGHTS, key=lambda v: abs(v - height))
        if p not in self.janai:
            path = MODELS / 'mangajanai' / f'2x_MangaJaNai_{p}p_V1_ESRGAN_{JANAI_HEIGHTS[p]}.onnx'
            if not path.exists():
                self.fetch_janai()
            providers = ['CPUExecutionProvider'] if self.cpu else ort.get_available_providers()
            self.janai[p] = ort.InferenceSession(str(path), providers=providers)
        return self.janai[p]

    def illustration_session(self):
        import onnxruntime as ort
        import zipfile
        if 'colour' not in self.janai:
            path = MODELS / 'mangajanai' / ILLU_FILE
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                archive = path.parent / 'download.zip'
                print('IllustrationJaNai: fetching its models (70 MB, once)...', flush=True)
                urllib.request.urlretrieve(ILLU_URL, archive)
                with zipfile.ZipFile(archive) as z:
                    path.write_bytes(z.read(ILLU_FILE))
                archive.unlink()
            providers = ['CPUExecutionProvider'] if self.cpu else ort.get_available_providers()
            self.janai['colour'] = ort.InferenceSession(str(path), providers=providers)
        return self.janai['colour']

    def fetch_janai(self):
        import py7zr
        folder = MODELS / 'mangajanai'
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / 'download.7z'
        print('MangaJaNai: fetching its models (420 MB, once)...', flush=True)
        urllib.request.urlretrieve(JANAI_URL, archive)
        with py7zr.SevenZipFile(archive) as z:
            z.extract(folder, targets=[n for n in z.getnames() if n.startswith('2x_')])
        archive.unlink()

    def janai_page(self, page: np.ndarray) -> np.ndarray:
        h, w, _ = page.shape
        if is_colour(page):
            sess = self.illustration_session()
        else:
            sess = self.janai_session(h)
            page = levels_table(*LEVELS)[page]
        name = sess.get_inputs()[0].name
        half = 'float16' in sess.get_inputs()[0].type
        pad, tile = 32, 384
        src = np.pad(page, ((pad, pad + 3), (pad, pad + 3), (0, 0)), mode='reflect')
        out = np.zeros((h * 2, w * 2, 3), np.uint8)
        for y in range(0, h, tile):
            th = min(tile, h - y)
            for x in range(0, w, tile):
                tw = min(tile, w - x)
                t = time.time()
                # the model wants sizes in multiples of 4
                part = src[y:y + th + (-th) % 4 + 2 * pad, x:x + tw + (-tw) % 4 + 2 * pad]
                a = part.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
                r = sess.run(None, {name: a.astype(np.float16) if half else a})[0][0].astype(np.float32)
                r = r[:, pad * 2:pad * 2 + th * 2, pad * 2:pad * 2 + tw * 2]
                out[y * 2:(y + th) * 2, x * 2:(x + tw) * 2] = np.clip(r.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                self.rest(time.time() - t)
        return out


def make_handler(worker: Worker, token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        timeout = 60  # a client that sends nothing for a minute loses its connection (and its thread)

        def log_message(self, *args):
            pass

        def reply(self, code: int, body: bytes, kind: str):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            if code >= 400:  # the request's body may be unread: this connection cannot go on
                self.send_header('Connection', 'close')
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def say(self, code: int, **what):
            self.reply(code, json.dumps(what).encode(), 'application/json')

        def allowed(self) -> bool:
            return secrets.compare_digest(self.headers.get('X-Token', ''), token)

        def do_GET(self):
            if urlparse(self.path).path != '/health':
                return self.say(404, error='not found')
            if not self.allowed():
                return self.say(403, error='wrong token')
            self.say(200, ok=True, models=[*NCNN, 'mangajanai'], playing=someone_plays(), waiting=worker.jobs.qsize())

        def do_POST(self):
            url = urlparse(self.path)
            size = int(self.headers.get('Content-Length') or 0)
            if url.path != '/sharpen':
                return self.say(404, error='not found')
            if not self.allowed():
                return self.say(403, error='wrong token')
            if not 0 < size <= MAX_BODY:
                return self.say(413, error='no page, or a page over 30 MB')
            model = (parse_qs(url.query).get('model') or ['cugan-clean'])[0]
            if model not in NCNN and model != 'mangajanai':
                return self.say(400, error=f'unknown model {model}')
            data = self.rfile.read(size)
            try:
                self.reply(200, worker.submit(model, data), 'image/jpeg')
            except queue.Full:
                self.say(503, error='busy')
            except Exception as e:
                print(f'{model}: {e!r}', flush=True)
                self.say(500, error=str(e))
    return Handler


def main():
    global LEVELS
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8805)
    ap.add_argument('--share', type=float, default=0.25, help='share of the time it works while the PC is in use (1 = no limit)')
    ap.add_argument('--cpu', action='store_true', help='never use the graphics card')
    ap.add_argument('--log', help='write what it does to this file (needed with pythonw, which has no console)')
    ap.add_argument('--levels', default=','.join(str(v) for v in LEVELS),
                    help='black,gamma,white before MangaJaNai on black-and-white pages (0,1,255 = off)')
    args = ap.parse_args()
    LEVELS = tuple(float(v) for v in args.levels.split(','))
    assert len(LEVELS) == 3 and LEVELS[1] > 0 and LEVELS[0] < LEVELS[2], '--levels wants black,gamma,white'
    if args.log:
        sys.stdout = sys.stderr = open(args.log, 'a', buffering=1, encoding='utf-8')

    token_file = HERE / 'token.txt'
    if not token_file.exists():
        token_file.write_text(secrets.token_urlsafe(9))
    token = token_file.read_text().strip()
    if sys.platform == 'win32':  # a game comes first
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Worker(args.share, args.cpu), token))
    # the code goes to the console only, never into a log file
    print(f'kumahon-sharpen on port {args.port}' + ('' if args.log else f'; token: {token}'), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()

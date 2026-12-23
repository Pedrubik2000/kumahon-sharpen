"""kumahon-sharpen: a PC redraws manga pages at twice their size for the kumahon reader.

    python server.py [--port 8805] [--host 0.0.0.0] [--share 0.25] [--cpu] [--log file]

GET  /health                 -> {"ok": true, "models": [...], "hayai": true, "playing": false}
POST /sharpen?model=<name>   body = one image (jpeg, png, webp)  -> the page at 2x as JPEG (&format=png: lossless PNG)
     header X-Token: the text in token.txt (made at the first start); not needed from 127.0.0.1
POST /hayai                  body = one page, header X-Boxes = JSON [[xmin, ymin, xmax, ymax], ...] (0..1)
     -> {"texts": [...]}: Hayai OCR v2.7 reads each box (models/hayai/, never in git), on the CPU

Models: cugan, cugan-clean (Real-CUGAN, with noise removal), waifu2x, waifu2x-clean, nomos (2xNomosUni SPAN, ONNX),
mangajanai48 and illustrationjanai (JaNai, CC BY-NC-SA: only when their files are in models/janai/).
'mangajanai' (gone since 2026-12-03, too slow) is still accepted from older apps and means nomos.
One worker thread owns the graphics card: requests are served one after another, except that a small image
(under QUICK_PIXELS, or ?priority=1) cuts in between two tiles of a page being made (Compare crops, small pages).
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

import hayai

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
MAX_BODY = 30 * 1024 * 1024
MAX_PIXELS = 12_000_000
QUICK_PIXELS = 200_000  # a Compare crop or a small page: served between two tiles of a big one
IDLE_S = 15 * 60

# name -> (files without extension, input blob, output blob, context a tile needs)
NCNN = {
    'cugan': ('realcugan/up2x-no-denoise', 'in0', 'out0', 18),
    'cugan-clean': ('realcugan/up2x-denoise3x', 'in0', 'out0', 18),
    'waifu2x': ('waifu2x/scale2.0x_model', 'Input1', 'Eltwise4', 7),
    'waifu2x-clean': ('waifu2x/noise2_scale2.0x_model', 'Input1', 'Eltwise4', 7),
    'mangajanai48': ('janai/mangajanai_span48_2x', 'in0', 'out0', 10),
    'illustrationjanai': ('janai/illustrationjanai_v3denoise_2x', 'in0', 'out0', 12),
}
# The two JaNai models (CC BY-NC-SA 4.0) are never in git: models/janai/ is filled by hand on this PC.


def present() -> list[str]:
    return [m for m, v in NCNN.items() if (MODELS / (v[0] + '.bin')).is_file()] + (['nomos'] if NOMOS.is_file() else [])
# 2xNomosUni_span_multijpg (Phips, CC BY 4.0): SPAN, as fast as Real-CUGAN, keeps dot screens, any page (colour too).
# Run with ONNX Runtime (DirectML on Windows when onnxruntime-directml is installed).
NOMOS = MODELS / 'nomos' / '2xNomosUni_span_multijpg.onnx'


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
        self.quick: queue.Queue = queue.Queue(maxsize=8)  # small jobs, run in rest() between two tiles of a page
        self.in_quick = False
        self.ncnn_nets = {}
        self.nomos = None
        self.playing = False
        threading.Thread(target=self.run, name='sharpen', daemon=True).start()

    def submit(self, model: str, data: bytes, quick: bool = False, png: bool = False) -> bytes:
        done = threading.Event()
        box = {}
        (self.quick if quick else self.jobs).put((model, data, png, box, done), timeout=10)
        if not done.wait(600):  # a stuck graphics driver must not hold this request for ever
            raise TimeoutError('no answer from the worker in 10 minutes')
        if 'error' in box:
            raise box['error']
        return box['jpeg']

    def run(self):
        while True:
            try:
                job = self.quick.get_nowait()
            except queue.Empty:
                try:
                    job = self.jobs.get(timeout=0.05)
                except queue.Empty:
                    continue
            self.serve(*job)

    def serve(self, model, data, png, box, done):
        try:
            box['jpeg'] = self.sharpen(model, data, png)
        except Exception as e:  # the thread must live on
            box['error'] = e
        done.set()

    def run_quick(self):
        """Small jobs waiting now, served in the middle of a page (same thread: ncnn allows no second one)."""
        if self.in_quick:
            return
        self.in_quick = True
        try:
            while True:
                try:
                    job = self.quick.get_nowait()
                except queue.Empty:
                    return
                self.serve(*job)
        finally:
            self.in_quick = False

    def rest(self, worked: float):
        """Between two tiles: small jobs first, then, when someone uses the PC, work only `share` of the time."""
        self.run_quick()
        self.playing = someone_plays()
        if self.playing and 0 < self.share < 1:
            time.sleep(min(worked * (1 / self.share - 1), 2.0))

    def sharpen(self, model: str, data: bytes, png: bool = False) -> bytes:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise ValueError('page too large')
        if image.mode in ('RGBA', 'LA', 'P'):  # the models know no transparency: on white, as paper
            rgba = image.convert('RGBA')
            image = Image.new('RGB', rgba.size, 'white')
            image.paste(rgba, mask=rgba.split()[3])
        page = np.asarray(image.convert('RGB'))
        start = time.time()
        out = self.nomos_page(page) if model == 'nomos' else self.ncnn_page(model, page)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, 'PNG') if png else Image.fromarray(out).save(buf, 'JPEG', quality=95)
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
                r = np.array(res)
                if r.shape == (3, part.shape[0] * 2, part.shape[1] * 2):
                    offset = pad * 2
                elif r.shape == (3, (th + th % 2) * 2, (tw + tw % 2) * 2):
                    offset = 0
                else:
                    raise RuntimeError(f'{model} tile {x},{y} returned unexpected shape {r.shape}')
                r = r[:, offset:offset + th * 2, offset:offset + tw * 2]
                out[y * 2:(y + th) * 2, x * 2:(x + tw) * 2] = np.clip(r.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                self.rest(time.time() - t)
        return out

    # --- NomosUni: ONNX (DirectML on Windows when onnxruntime-directml is installed, else what onnxruntime has) ---

    def nomos_page(self, page: np.ndarray) -> np.ndarray:
        import onnxruntime as ort
        if self.nomos is None:
            providers = ['CPUExecutionProvider'] if self.cpu else ort.get_available_providers()
            self.nomos = ort.InferenceSession(str(NOMOS), providers=providers)
        return self.onnx_page(self.nomos, page)

    def onnx_page(self, sess, page: np.ndarray) -> np.ndarray:
        h, w, _ = page.shape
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


def make_handler(worker: Worker, token: str, reader: hayai.Reader):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        timeout = 60  # a client that sends nothing for a minute loses its connection (and its thread)

        def log_message(self, *args):
            pass

        def reply(self, code: int, body: bytes, kind: str):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            if kind in ('image/png', 'image/jpeg'):
                self.send_header('X-Kumahon-Aligned', '1')
            if code >= 400:  # the request's body may be unread: this connection cannot go on
                self.send_header('Connection', 'close')
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def say(self, code: int, **what):
            self.reply(code, json.dumps(what).encode(), 'application/json')

        def allowed(self) -> bool:
            if self.client_address[0] in ('127.0.0.1', '::1'):
                return True
            return secrets.compare_digest(self.headers.get('X-Token', ''), token)

        def do_GET(self):
            if urlparse(self.path).path != '/health':
                return self.say(404, error='not found')
            if not self.allowed():
                return self.say(403, error='wrong token')
            self.say(200, ok=True, models=present(), hayai=hayai.present(), playing=someone_plays(), waiting=worker.jobs.qsize() + worker.quick.qsize())

        def do_POST(self):
            url = urlparse(self.path)
            size = int(self.headers.get('Content-Length') or 0)
            if url.path not in ('/sharpen', '/hayai'):
                return self.say(404, error='not found')
            if not self.allowed():
                return self.say(403, error='wrong token')
            if not 0 < size <= MAX_BODY:
                return self.say(413, error='no page, or a page over 30 MB')
            if url.path == '/hayai':
                return self.hayai(size)
            model = (parse_qs(url.query).get('model') or ['cugan-clean'])[0]
            if model == 'mangajanai':  # apps before 1.6.6
                model = 'nomos'
            if model not in NCNN and model != 'nomos':
                return self.say(400, error=f'unknown model {model}')
            if model not in present():
                return self.say(404, error=f'model {model} is not on this PC')
            data = self.rfile.read(size)
            try:
                q = parse_qs(url.query).get('priority') == ['1']
                if not q:
                    try:
                        w, h = Image.open(io.BytesIO(data)).size  # the header only
                        q = w * h < QUICK_PIXELS
                    except Exception:
                        pass  # sharpen() reports a bad image
                png = parse_qs(url.query).get('format') == ['png']
                self.reply(200, worker.submit(model, data, q, png), 'image/png' if png else 'image/jpeg')
            except queue.Full:
                self.say(503, error='busy')
            except Exception as e:
                print(f'{model}: {e!r}', flush=True)
                self.say(500, error=str(e))
        def hayai(self, size: int):
            if not hayai.present():
                return self.say(404, error='Hayai is not on this PC')
            try:
                boxes = json.loads(self.headers.get('X-Boxes') or '[]')
                assert isinstance(boxes, list) and all(len(b) == 4 for b in boxes)
            except Exception:
                return self.say(400, error='X-Boxes must be a JSON list of [xmin, ymin, xmax, ymax]')
            data = self.rfile.read(size)
            try:
                image = Image.open(io.BytesIO(data))
                if image.width * image.height > MAX_PIXELS:
                    return self.say(400, error='page too large')
                if image.mode in ('RGBA', 'LA', 'P'):
                    rgba = image.convert('RGBA')
                    image = Image.new('RGB', rgba.size, 'white')
                    image.paste(rgba, mask=rgba.split()[3])
                start = time.time()
                texts = reader.read(image.convert('RGB'), boxes)
                print(f'{time.strftime("%H:%M:%S")} hayai {len(boxes)} boxes {time.time() - start:.1f} s', flush=True)
                self.say(200, texts=texts)
            except Exception as e:
                print(f'hayai: {e!r}', flush=True)
                self.say(500, error=str(e))
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8805)
    ap.add_argument('--share', type=float, default=0.25, help='share of the time it works while the PC is in use (1 = no limit)')
    ap.add_argument('--cpu', action='store_true', help='never use the graphics card')
    ap.add_argument('--hayai-threads', type=int, default=4, help='CPU threads for Hayai OCR')
    ap.add_argument('--log', help='write what it does to this file (needed with pythonw, which has no console)')
    args = ap.parse_args()
    if args.log:
        sys.stdout = sys.stderr = open(args.log, 'a', buffering=1, encoding='utf-8')

    token_file = HERE / 'token.txt'
    if not token_file.exists():
        token_file.write_text(secrets.token_urlsafe(9))
    token = token_file.read_text().strip()
    if sys.platform == 'win32':  # a game comes first
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Worker(args.share, args.cpu), token, hayai.Reader(args.hayai_threads)))
    # the code goes to the console only, never into a log file
    print(f'kumahon-sharpen on port {args.port}' + ('' if args.log else f'; token: {token}'), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()

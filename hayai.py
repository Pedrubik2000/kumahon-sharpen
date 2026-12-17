import json
import math
import threading
from pathlib import Path

import numpy as np
from PIL import Image

DIR = Path(__file__).resolve().parent / 'models' / 'hayai'
FILES = ('hayai_prefill_int8.onnx', 'hayai_decode_int8.onnx', 'pos_embedding.npy', 'tokenizer.json')

PS, MINP, MAXS, PADM = 16, 64, 4.0, 8
BOS, EOS, PAD = 16001, 16002, 16000


def naflex(h, w, mp):
    lo, hi = 1e-5, MAXS
    while hi - lo >= 1e-5:
        s = 0.5 * (lo + hi)
        th = max(PS, math.ceil(h * s / PS) * PS)
        tw = max(PS, math.ceil(w * s / PS) * PS)
        if (th // PS) * (tw // PS) <= mp:
            lo = s
        else:
            hi = s
    th = max(PS, math.ceil(h * lo / PS) * PS)
    tw = max(PS, math.ceil(w * lo / PS) * PS)
    nh, nw = th // PS, tw // PS
    if nh * nw < MINP:
        smin, smax, tmin = lo, 100.0, min(MINP, mp)
        while smax - smin >= 1e-5:
            s = 0.5 * (smin + smax)
            cth = max(PS, math.ceil(h * s / PS) * PS)
            ctw = max(PS, math.ceil(w * s / PS) * PS)
            if (cth // PS) * (ctw // PS) <= tmin:
                smin = s
            else:
                smax = s
        th = max(PS, math.ceil(h * smin / PS) * PS)
        tw = max(PS, math.ceil(w * smin / PS) * PS)
        nh, nw = th // PS, tw // PS
    return th, tw, nh, nw


def best_mp(h, w):
    h, w = max(1, h), max(1, w)

    def ev(mp):
        th, tw, nh, nw = naflex(h, w, mp)
        return nh * nw, min(th / h, tw / w)
    n128, s128 = ev(128)
    n192, s192 = ev(192)
    n256, s256 = ev(256)
    n384, _ = ev(384)
    if n128 == n384:
        return 128
    aspect = max(h, w) / min(h, w)
    woh = w / h
    square = 0.77 <= woh <= 1.30
    horiz = woh > 1.30
    if not square:
        if not horiz and s128 >= 1.65 and aspect < 3.8:
            return 128
        if horiz and s128 >= 2.35 and aspect < 3.2:
            return 128
    if n384 > n256 and aspect >= 5.0 and s256 < 1.25:
        return 384
    if n192 == n128:
        return 128
    if n256 == n192:
        return 192
    if not square:
        if not horiz and s192 >= 1.55 and aspect < 3.6:
            return 192
        if horiz and s192 >= 1.85 and aspect < 3.0:
            return 192
    return 256


def aa1d(out_sz, in_sz):
    scale = in_sz / out_sz
    inv = 1.0 / scale if scale > 1.0 else 1.0
    wts = np.zeros((out_sz, in_sz), np.float32)
    for i in range(out_sz):
        c = scale * (i + 0.5)
        for j in range(in_sz):
            wts[i, j] = max(0.0, 1.0 - abs((j + 0.5) - c) * inv)
        wts[i] /= max(wts[i].sum(), 1e-12)
    return wts


def byte_decoder():
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, extra = {}, 256
    for b in range(256):
        cp = b if b in direct else extra
        if b not in direct:
            extra += 1
        table[chr(cp)] = b
    return table


class Hayai:
    def __init__(self, threads):
        tok = json.loads((DIR / 'tokenizer.json').read_text(encoding='utf-8'))
        vocab = tok['model']['vocab']
        n = max(max(vocab.values()), max(a['id'] for a in tok['added_tokens'])) + 1
        self.itos = [None] * n
        self.special = [False] * n
        for t, i in vocab.items():
            self.itos[i] = t
        for a in tok['added_tokens']:
            self.itos[a['id']] = a['content']
            self.special[a['id']] = bool(a.get('special'))
        self.bd = byte_decoder()
        grid = np.load(DIR / 'pos_embedding.npy')
        self.side = int(round(math.sqrt(grid.shape[0])))
        self.grid = grid.reshape(self.side, self.side, -1).astype(np.float32)
        self.pos_cache = {}
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        self.pre = ort.InferenceSession(str(DIR / 'hayai_prefill_int8.onnx'), o, providers=['CPUExecutionProvider'])
        self.dec = ort.InferenceSession(str(DIR / 'hayai_decode_int8.onnx'), o, providers=['CPUExecutionProvider'])

    def pos(self, nh, nw):
        k = (nh, nw)
        if k not in self.pos_cache:
            wh, ww = aa1d(nh, self.side), aa1d(nw, self.side)
            self.pos_cache[k] = np.einsum('ih,jw,hwd->ijd', wh, ww, self.grid).reshape(nh * nw, -1)
        return self.pos_cache[k]

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            if i < 0 or i >= len(self.itos) or self.special[i] or self.itos[i] is None:
                continue
            for ch in self.itos[i]:
                b = self.bd.get(ch)
                out += bytes([b]) if b is not None else ch.encode('utf-8')
        return out.decode('utf-8', errors='replace').strip()

    def crop(self, img, max_new=128):
        w, h = img.size
        mp = best_mp(h, w)
        th, tw, nh, nw = naflex(h, w, mp)
        px = np.asarray(img.resize((tw, th), Image.BILINEAR), np.float32) * (2.0 / 255.0) - 1.0
        patches = px.reshape(nh, PS, nw, PS, 3).transpose(0, 2, 1, 3, 4).reshape(nh * nw, PS * PS * 3)
        nkeep = max(PADM, -(-nh * nw // PADM) * PADM)
        pv = np.zeros((1, nkeep, PS * PS * 3), np.float32)
        pv[0, :nh * nw] = patches
        pe = np.zeros((1, nkeep, self.grid.shape[2]), np.float32)
        pe[0, :nh * nw] = self.pos(nh, nw)
        lvis = ((nh + 1) // 2) * ((nw + 1) // 2)
        logits, k, v, vis = self.pre.run(None, {
            'pixel_values': pv, 'pos_embeds': pe, 'spatial_shapes': np.array([[nh, nw]], np.int64),
            'bos_ids': np.array([[BOS]], np.int64), 'l_vis_arange': np.arange(lvis, dtype=np.int64)})
        t = int(logits[0].argmax())
        seq = [t]
        step = 1
        while t not in (EOS, PAD) and step < max_new:
            mask = np.concatenate([vis.astype(np.int64), np.ones((1, step), np.int64)], axis=1)
            logits, k, v = self.dec.run(None, {
                'input_ids': np.array([[t]], np.int64), 'past_attention_mask': mask,
                'position_id': np.array([step], np.int64), 'k_cache_in': k, 'v_cache_in': v})
            t = int(logits[0].argmax())
            seq.append(t)
            step += 1
        return self.decode(seq)


def present() -> bool:
    return all((DIR / f).is_file() for f in FILES)


def crop_rect(box, w, h):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    px, py = max(bw * 0.06, 4.0 / w), max(bh * 0.06, 4.0 / h)
    left = min(max(math.floor((x0 - px) * w), 0), w - 1)
    top = min(max(math.floor((y0 - py) * h), 0), h - 1)
    right = min(max(math.ceil((x1 + px) * w), left + 1), w)
    bottom = min(max(math.ceil((y1 + py) * h), top + 1), h)
    return left, top, right, bottom


class Reader:
    def __init__(self, threads: int):
        self.threads = threads
        self.engine = None
        self.lock = threading.Lock()

    def read(self, image: Image.Image, boxes) -> list[str]:
        with self.lock:
            if self.engine is None:
                self.engine = Hayai(self.threads)
            w, h = image.size
            texts = []
            for box in boxes:
                left, top, right, bottom = crop_rect(box, w, h)
                if right - left < 4 or bottom - top < 4:
                    texts.append('')
                    continue
                texts.append(self.engine.crop(image.crop((left, top, right, bottom))))
            return texts

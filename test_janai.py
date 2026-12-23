"""python test_janai.py: both JaNai models (when their files are here) turn a small page into the same picture at 2x."""
import numpy as np
import server

w = server.Worker(share=1, cpu=True)
page = np.zeros((421, 433, 3), np.uint8)
page[31:395, 55:396] = 255
page[404:416, 405:428] = 255
for m in ('mangajanai48', 'illustrationjanai'):
    assert m in server.present(), m
    out = w.ncnn_page(m, page)
    assert out.shape == (842, 866, 3), (m, out.shape)
    for line, left, right in (
        (out[200, :, 0], 110, 792),
        (out[:, 200, 0], 62, 790),
        (out[820, :, 0], 810, 856),
        (out[:, 830, 0], 808, 832),
    ):
        ink = np.flatnonzero(line > 127)
        assert len(ink) and abs(ink[0] - left) <= 1 and abs(ink[-1] + 1 - right) <= 1, (m, left, right, ink[:1], ink[-1:])
print('ok', server.present())

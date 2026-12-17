"""python test_janai.py: both JaNai models (when their files are here) turn a small page into the same picture at 2x."""
import numpy as np
import server

w = server.Worker(share=1, cpu=True)
page = np.zeros((100, 150, 3), np.uint8)
page[:, 75:] = 255
for m in ('mangajanai48', 'illustrationjanai'):
    assert m in server.present(), m
    out = w.ncnn_page(m, page)
    assert out.shape == (200, 300, 3), (m, out.shape)
    assert out[:, :140].mean() < 30 and out[:, 160:].mean() > 225, (m, out[:, :140].mean(), out[:, 160:].mean())
print('ok', server.present())

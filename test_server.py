"""python test_server.py: NomosUni on the CPU turns a small page into one twice its size, the same picture."""
import numpy as np
import server

w = server.Worker(share=1, cpu=True)
page = np.zeros((100, 150, 3), np.uint8)
page[:, 75:] = 255
out = w.nomos_page(page)
assert out.shape == (200, 300, 3), out.shape
assert out[:, :140].mean() < 30 and out[:, 160:].mean() > 225, (out[:, :140].mean(), out[:, 160:].mean())
print('ok')

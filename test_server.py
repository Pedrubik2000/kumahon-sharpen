"""python test_server.py: the pure parts of server.py (no model, no network)."""
import numpy as np
import server

t = server.levels_table(1, 0.72, 251)
assert t[0] == 0 and t[251] == 255 and t[255] == 255 and 98 <= t[128] <= 100, t[128]
assert (server.levels_table(0, 1, 255) == np.arange(256)).all(), 'off must change nothing'
grey = np.full((200, 200, 3), 128, np.uint8)
half_red = grey.copy()
half_red[:, :100, 0] = 255
assert not server.is_colour(grey) and server.is_colour(half_red)
# text boxes: fractions of the page -> pixels; junk, empty and page-sized boxes are left out
got = server.parse_boxes('0.1,0.2,0.3,0.4;junk;0.5,0.5,0.5,0.9;0,0,1,1;nan,0,1,1;inf,0,1,1;1e400,0,1,1;-1,0.9,0.2,2', 1000, 2000)
assert got == [(100, 400, 300, 800), (0, 1800, 200, 2000)], got
assert server.parse_boxes('', 10, 10) == []
f = server.feather(40, 60, 16)
assert f.shape == (40, 60, 1) and f[0, 0, 0] < 0.1 and f[20, 30, 0] == 1 and f[20, 0, 0] < 0.1
print('ok')

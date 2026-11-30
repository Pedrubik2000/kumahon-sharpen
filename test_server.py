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
print('ok')

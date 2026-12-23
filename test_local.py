"""python test_local.py: /health answers this PC without a code and another address only with it."""
import json
import queue
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import hayai
import server


class Idle:
    jobs = queue.Queue()
    quick = queue.Queue()

    def submit(self, model, data, q, png):
        return data


httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(Idle(), 'secret', hayai.Reader(1)))
threading.Thread(target=httpd.serve_forever, daemon=True).start()
url = f'http://127.0.0.1:{httpd.server_address[1]}/health'
assert json.load(urllib.request.urlopen(url))['ok'] is True
for suffix in ('', '&format=png'):
    req = urllib.request.Request(url.replace('/health', '/sharpen?model=cugan-clean' + suffix), data=b'test')
    with urllib.request.urlopen(req) as response:
        assert response.headers['X-Kumahon-Aligned'] == '1'

handler = server.make_handler(Idle(), 'secret', hayai.Reader(1))
probe = handler.__new__(handler)
probe.client_address = ('192.168.0.154', 5000)
probe.headers = {}
assert probe.allowed() is False
probe.headers = {'X-Token': 'secret'}
assert probe.allowed() is True
httpd.shutdown()
print('ok')

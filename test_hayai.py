import io
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from PIL import Image

import hayai
import server

PAGE = r'C:\dojo\work\upscale-bench\pages\bad\b03_mashle.png'
LENS = r'C:\dojo\work\ocr-bench\raw\lens\bad__b03_mashle.json'


class HayaiRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(server.Worker(1.0, True), 'tok', hayai.Reader(4)))
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.base = f'http://127.0.0.1:{cls.http.server_address[1]}'

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()

    def post(self, body, boxes):
        req = urllib.request.Request(self.base + '/hayai', data=body, headers={'X-Boxes': boxes})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_reads_the_lens_boxes(self):
        blocks = json.load(open(LENS, encoding='utf-8'))['merged']
        boxes = [[b['box'][0], b['box'][1], b['box'][0] + b['box'][2], b['box'][1] + b['box'][3]] for b in blocks]
        code, out = self.post(open(PAGE, 'rb').read(), json.dumps(boxes))
        self.assertEqual(code, 200)
        self.assertEqual(len(out['texts']), len(boxes))
        self.assertEqual(out['texts'][0], '僕はお父様の期待に応えるようにつくられた')

    def test_bad_boxes(self):
        buf = io.BytesIO()
        Image.new('RGB', (64, 64), 'white').save(buf, 'PNG')
        self.assertEqual(self.post(buf.getvalue(), '{"x": 1}')[0], 400)

    def test_health_says_hayai(self):
        with urllib.request.urlopen(self.base + '/health') as r:
            self.assertTrue(json.loads(r.read())['hayai'])


if __name__ == '__main__':
    unittest.main()

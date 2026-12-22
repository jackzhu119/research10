import hashlib,unittest,orjson
from glove_clocks import frames
class Parse(unittest.TestCase):
    def test_stream(self):
        data=b'[{"z":{"a":[1,2]}\n},\n{"y":3\n},\n{"k":12\n}]\n'
        for n in range(2,len(data)+2):
            q={}
            self.assertEqual(list(frames((data[i:i+n]for i in range(0,len(data),n)),q)),orjson.loads(data))
            self.assertEqual(q['bytes'],len(data))
            self.assertEqual(q['sha256'],hashlib.sha256(data).hexdigest())

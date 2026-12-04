"""Read GGUF metadata and stored tensor extents without loading tensor data."""
import math
from pathlib import Path
import re
import struct

def inventory(path):
    with open(path, 'rb') as f:
        def number(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
        def string():
            return f.read(number('Q')).decode('utf-8')
        def value(kind, keep=True):
            if kind == 8:
                n = number('Q')
                if keep:
                    return f.read(n).decode('utf-8')
                f.seek(n, 1)
                return
            if kind == 9:
                subtype, length = number('I'), number('Q')
                if not keep and subtype != 8 and subtype != 9:
                    f.seek(struct.calcsize(formats[subtype]) * length, 1)
                    return
                return [value(subtype, keep) for _ in range(length)] if keep else skip_array(subtype, length)
            return number(formats[kind])
        def skip_array(kind, length):
            for _ in range(length):
                value(kind, False)
        formats = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        if f.read(4) != b'GGUF' or number('I') != 3:
            raise ValueError('Expected GGUF version 3')
        tensors, fields = number('Q'), number('Q')
        metadata = {}
        for _ in range(fields):
            name, kind = string(), number('I')
            keep = not name.startswith('tokenizer.')
            v = value(kind, keep)
            if keep:
                metadata[name] = v
        rows = []
        for _ in range(tensors):
            name, ndims = string(), number('I')
            dims = [number('Q') for _ in range(ndims)]
            rows.append({'name': name, 'dims': dims, 'type': number('I'), 'offset': number('Q'),
                         'elements': math.prod(dims)})
        align = metadata.get('general.alignment', 32)
        start = (f.tell() + align - 1) // align * align
    rows.sort(key=lambda r:r['offset'])
    end = Path(path).stat().st_size - start
    for i, row in enumerate(rows):
        row['stored_bytes'] = (rows[i+1]['offset'] if i+1 < len(rows) else end) - row['offset']
    emb = next(r for r in rows if r['name'] == 'token_embd.weight')
    head = next((r for r in rows if r['name'] == 'output.weight'), None)
    total = sum(r['stored_bytes'] for r in rows)
    forward = total if head is None else total - emb['stored_bytes']
    layers = sorted({int(m.group(1)) for r in rows if (m := re.match(r'blk\.(\d+)\.attn_k\.weight$', r['name']))})
    return {'metadata':metadata, 'tensors':rows, 'tensor_data_start':start, 'tensor_stored_bytes':total,
            'embedding_bytes':emb['stored_bytes'], 'head_bytes':(head or emb)['stored_bytes'],
            'short_forward_weight_bytes':forward, 'full_attention_layers':layers,
            'trunk_params':sum(r['elements'] for r in rows if r['name'] not in ('token_embd.weight','output.weight'))}

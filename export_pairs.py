"""Create a text-only prompt/completion view for import. Keep the test set separate."""
from pathlib import Path
import json
from grouped import grouped

def render(r):
    command='Lookup' if r['split']=='lookup' else 'Add modulo 97'
    return dict(prompt=f"{command} ({r['a']:02d}, {r['b']:02d}) =",
                completion=str(r['answer']),domain=command)

if __name__=='__main__':
    dest=Path('text_pairs')
    dest.mkdir(exist_ok=True)
    original=list(grouped())
    for split in ['train','test']:
        records=[render(r) for r in original if (r['split']=='sum_test')==(split=='test')]
        assert len(records)==len({r['prompt'] for r in records})
        assert len(records)==(10468 if split=='train' else 941)
        (dest/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))

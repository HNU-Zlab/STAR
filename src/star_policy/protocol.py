"""Frozen evaluation inputs and episode-weighted score aggregation."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_jobs(benchmark):
    if benchmark == 'standard':
        return json.loads((ROOT / 'protocols/libero_standard_jobs.json').read_text())
    if benchmark == 'plus':
        with gzip.open(ROOT / 'protocols/libero_plus_jobs.json.gz', 'rt') as stream:
            return json.load(stream)
    raise ValueError('Choose standard or plus')


def summarize(records, expected_jobs):
    categories = {}
    keys = set()
    for record in records:
        if record['key'] in keys:
            raise ValueError(f'Duplicate result: {record["key"]}')
        keys.add(record['key'])
        item = categories.setdefault(record['category'], {'successes': 0, 'episodes': 0})
        episodes = record['episodes']
        item['successes'] += sum(bool(ep['success']) for ep in episodes)
        item['episodes'] += len(episodes)
    for item in categories.values():
        item['percent'] = 100 * item['successes'] / item['episodes']
    def pooled(items):
        items = list(items)
        n = sum(x['episodes'] for x in items)
        return {'successes': sum(x['successes'] for x in items), 'episodes': n,
                'percent': 100 * sum(x['successes'] for x in items) / n if n else None}
    return {'complete': keys == set(expected_jobs), 'completed_jobs': len(keys),
            'expected_jobs': len(expected_jobs), 'categories': categories,
            'all_categories_pooled': pooled(categories.values()),
            'six_non_language_pooled': pooled(v for k, v in categories.items() if k != 'language')}

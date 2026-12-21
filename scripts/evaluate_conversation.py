"""Measure what conversation memory adds, on follow-up questions.

Each case in evaluation/conversation_set.json is a short chat whose last turn only
makes sense with the earlier turns ("What information does its API provide?").
The script asks the last turn twice:

* with memory    - the earlier turns are sent first on the same thread_id, so the
                   graph can resolve "its" through the contextualize node;
* without memory - the last turn alone, on a fresh thread, like the old pipeline.

It reports Hit@1 / Hit@5 on the last turn and how often it was (wrongly) refused.
"""
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rag import RAGPipeline

DEFAULT_SET = ROOT / 'evaluation' / 'conversation_set.json'
OUT = ROOT / 'evaluation' / 'conversation_metrics.json'


def score(state, expected):
    titles = [d['chunk']['title'] for d in state['documents']]
    return {
        'hit_at_1': bool(titles and titles[0] in expected),
        'hit_at_5': bool(expected.intersection(titles)),
        'refused': state['refused'],
        'query': state['query_history'][0] if state['query_history'] else '',
    }


def evaluate(test_set=DEFAULT_SET, top_k=5):
    cases = json.loads(Path(test_set).read_text(encoding='utf-8'))
    rag = RAGPipeline(memory=True)
    per_case, totals = [], {'with_memory': {}, 'without_memory': {}}
    for case in cases:
        expected = set(case['expected_titles'])
        *earlier, last = case['turns']

        thread = str(uuid.uuid4())
        for turn in earlier:
            rag.run(turn, top_k, thread_id=thread)
        with_mem = score(rag.run(last, top_k, thread_id=thread), expected)
        without_mem = score(rag.run(last, top_k, thread_id=str(uuid.uuid4())), expected)
        per_case.append({'id': case['id'], 'follow_up': last,
                         'with_memory': with_mem, 'without_memory': without_mem})

    n = len(cases)
    for mode in totals:
        totals[mode] = {
            'hit_rate_at_1': round(sum(c[mode]['hit_at_1'] for c in per_case) / n, 3),
            f'hit_rate_at_{top_k}': round(sum(c[mode]['hit_at_5'] for c in per_case) / n, 3),
            'wrongly_refused': sum(c[mode]['refused'] for c in per_case),
        }
    result = {'cases': n, **totals, 'per_case': per_case}
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


if __name__ == '__main__':
    result = evaluate(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SET)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}, indent=2))
    for c in result['per_case']:
        print(f"{c['id']}: memory hit@1={c['with_memory']['hit_at_1']} refused={c['with_memory']['refused']} | "
              f"no memory hit@1={c['without_memory']['hit_at_1']} refused={c['without_memory']['refused']}")
    print(f'Details: {OUT}')

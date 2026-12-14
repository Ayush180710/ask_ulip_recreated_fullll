"""Evaluate retrieval and corpus-bound refusal behaviour on a labelled test set.

Every question runs through the full LangGraph graph (retrieve -> rerank -> grade ->
optional rewrite loop -> generate/refuse) with memory switched off, so each question is
judged on its own. Hit@k is measured on the documents the graph ended with, and refusal
on whether the graph took the refuse branch.

Usage:
    python scripts/evaluate_retrieval.py                     # default settings
    python scripts/evaluate_retrieval.py --max-rewrites 0    # retry loop off
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MAX_REWRITES
from src.rag import RAGPipeline

DEFAULT_SET = ROOT / 'evaluation' / 'evaluation_set.json'
OUT = ROOT / 'evaluation' / 'retrieval_results.csv'
METRICS = ROOT / 'evaluation' / 'metrics.json'


def evaluate(test_set=DEFAULT_SET, top_k=5, max_rewrites=MAX_REWRITES, out=OUT, metrics_file=METRICS):
    cases = json.loads(Path(test_set).read_text(encoding='utf-8'))
    rag = RAGPipeline(memory=False, max_rewrites=max_rewrites)
    rows, answerable, hit_at_1, hit_at_k, out_of_corpus, refusals = [], 0, 0, 0, 0, 0
    false_refusals, rewrites_used = 0, 0
    for case in cases:
        state = rag.run(case['question'], top_k)
        docs = state['documents']
        titles = [d['chunk']['title'] for d in docs]
        expected = set(case['expected_titles'])
        top1_hit = bool(expected and titles and titles[0] in expected)
        topk_hit = bool(expected.intersection(titles))
        refused = state['refused']
        rewrites_used += state['rewrite_count']
        if case['answerable']:
            answerable += 1
            hit_at_1 += top1_hit
            hit_at_k += topk_hit
            false_refusals += refused
        else:
            out_of_corpus += 1
            refusals += refused
        rows.append({
            'id': case['id'], 'question': case['question'], 'answerable': case['answerable'],
            'expected_evidence': ' | '.join(case['expected_titles']),
            'top1': titles[0] if titles else '',
            'top1_score': round(docs[0]['score'], 4) if docs else '',
            'top1_rerank_score': round(docs[0]['rerank_score'], 4) if docs else '',
            'retrieved_titles': ' | '.join(titles),
            'hit_at_1': top1_hit if case['answerable'] else 'N/A',
            'hit_at_k': topk_hit if case['answerable'] else 'N/A',
            'refused': refused,
            'refusal_correct': refused if not case['answerable'] else 'N/A',
            'rewrites': state['rewrite_count'],
            'queries_tried': ' -> '.join(state['query_history']),
            'manual_answer_faithfulness': ''
        })
    with Path(out).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    metrics = {
        'pipeline': 'langgraph', 'max_rewrites': max_rewrites,
        'total_cases': len(cases), 'answerable_cases': answerable,
        'out_of_corpus_cases': out_of_corpus,
        'hit_rate_at_1': round(hit_at_1 / answerable, 3) if answerable else 0,
        f'hit_rate_at_{top_k}': round(hit_at_k / answerable, 3) if answerable else 0,
        'out_of_corpus_refusal_rate': round(refusals / out_of_corpus, 3) if out_of_corpus else 0,
        'answerable_refused': false_refusals,
        'total_rewrites': rewrites_used,
    }
    Path(metrics_file).write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('test_set', nargs='?', default=DEFAULT_SET)
    parser.add_argument('--max-rewrites', type=int, default=MAX_REWRITES)
    parser.add_argument('--out', default=OUT)
    parser.add_argument('--metrics', default=METRICS)
    args = parser.parse_args()
    metrics = evaluate(Path(args.test_set), max_rewrites=args.max_rewrites, out=args.out, metrics_file=args.metrics)
    print(json.dumps(metrics, indent=2))
    print(f'Detailed results: {args.out}')

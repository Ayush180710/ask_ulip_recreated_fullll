"""Print the Ask ULIP graph as a Mermaid diagram.

Paste the output into https://mermaid.live or a GitHub Markdown ```mermaid block to
see it drawn. No models are loaded: drawing only needs the nodes and edges, so the
components are passed as None.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.graph import build_graph

graph = build_graph(retriever=None, reranker=None, generator=None, rewriter=None, checkpointer=False)
print(graph.get_graph().draw_mermaid())

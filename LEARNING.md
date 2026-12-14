# Learning LangGraph with Ask ULIP

This file explains how the Ask ULIP pipeline was rebuilt as a LangGraph graph. It
assumes you know Python and the old pipeline (FAISS search, cross-encoder rerank,
refusal gate, Gemini answer). It does not assume you know LangChain or LangGraph.

## 1. Why a graph?

The old `RAGPipeline.ask` was one straight function: search, rerank, check score,
answer or refuse. That is fine until you want any of these:

- **Loops**: "if the evidence is weak, rephrase the query and search again".
- **Branches**: "if this is a follow-up, resolve it before searching".
- **Memory**: "remember what we talked about in this chat".
- **Visibility**: "which step decided to refuse, and why?"

You can write all of that with `if` and `while`, but it gets tangled fast. LangGraph
makes each step a named **node**, each "what happens next" an **edge**, and keeps
everything the steps share in one **state** object. The flow becomes something you
can draw, test step by step and reason about.

## 2. The six ideas you need

| Idea | What it is | Where it is in this repo |
|---|---|---|
| **State** | A dict that every node can read. Declared as a `TypedDict` so the keys are documented. | `src/graph/state.py` |
| **Node** | A plain function `state -> dict of changes`. It returns only the keys it changed; LangGraph merges them in. | `src/graph/nodes.py` |
| **Edge** | "After node A, always run node B." `graph.add_edge('A', 'B')` | `src/graph/builder.py` |
| **Conditional edge** | "After node A, call this function to choose the next node." `graph.add_conditional_edges('A', router, [...])` | `src/graph/builder.py` |
| **Reducer** | A rule for merging a key. By default a new value replaces the old one. `add_messages` *appends* instead, which is how chat history grows. | `messages` in `state.py` |
| **Checkpointer** | Saves the state after every step, per `thread_id`. Calling the graph again with the same `thread_id` starts from the saved state: that is memory. | `InMemorySaver` in `builder.py` |

`graph.compile(...)` turns the description into something runnable, and
`graph.invoke(input, config)` runs one turn.

## 3. The graph

Run `python scripts/show_graph.py` to print this yourself.

```mermaid
graph TD;
    START([start]) -. follow-up with history .-> contextualize
    START -. new question .-> retrieve
    contextualize --> retrieve
    retrieve --> rerank
    rerank --> grade
    grade -. relevant .-> generate
    grade -. weak, retries left .-> rewrite
    grade -. weak, no retries left .-> refuse
    rewrite --> retrieve
    generate --> END([end])
    refuse --> END
```

Solid arrows are normal edges. Dotted arrows are conditional edges: a routing
function picks one of them at run time.

## 4. The nodes, one by one

All of them are in `src/graph/nodes.py`, inside `make_nodes`.

**contextualize.** Only runs for follow-ups ("How many APIs does it have?"). It
reads earlier turns from memory and rewrites the question into a standalone one.
With a Gemini key it asks Gemini to do this. Offline it glues the previous user
question in front ("What is ULIP? How many APIs does it have?"). Writes
`standalone_question` and `search_query`.

**retrieve.** Embeds `search_query` with all-MiniLM-L6-v2 and takes the 15 nearest
chunks from FAISS. This is the cheap, wide net (recall). On a retry it also keeps
the previous shortlist, so a retry can only add evidence. Writes `candidates`.

**rerank.** The cross-encoder reads each (question, chunk) pair and scores how well
the chunk answers the question (precision). Keeps the top 5. Writes `documents`.
Note that it scores against the *user's* question, never the rewritten search
query. Section 7 explains why.

**grade.** The old refusal gate, now its own step. It looks at the best rerank
score and records `best_score` and `is_relevant` (score >= 2.0). It does not decide
where to go. The routing function after it does that.

**rewrite.** Runs when the grade was weak and retries remain (`MAX_REWRITES`,
default 1). Produces a different search query: Gemini when available, otherwise
the question with filler words removed. Increments `rewrite_count`, then the edge
goes back to `retrieve`. That edge is the loop.

**generate.** Calls Gemini with the top chunks (and the chat so far, for phrasing
only) and returns an answer with `[SOURCE n]` citations. Offline it shows the best
chunk verbatim. Appends the answer to `messages`.

**refuse.** Returns the fixed "not enough evidence" reply and appends it to
`messages`.

## 5. The edges and routing functions

- `START -> route_question -> contextualize | retrieve`: a follow-up (pronouns like
  "it" or "they", or a very short question) *and* earlier messages in this thread
  means contextualize first. Otherwise go straight to retrieve.
- `contextualize -> retrieve -> rerank -> grade`: fixed order.
- `grade -> route_after_grade -> generate | rewrite | refuse`: relevant means
  generate. Weak with retries left means rewrite. Weak with none left means refuse.
- `rewrite -> retrieve`: the retry loop. `MAX_REWRITES` guarantees it ends.
- `generate -> END`, `refuse -> END`.

## 6. How memory works here

1. The Streamlit app gives each browser session a random `thread_id`.
2. Every turn calls `graph.invoke({... 'messages': [HumanMessage(question)] ...},
   {'configurable': {'thread_id': thread_id}})`.
3. The checkpointer loads that thread's saved state. Because `messages` uses the
   `add_messages` reducer, the new question is *appended* to the saved history.
4. Nodes read earlier turns with `history_from_state`.
5. `generate` / `refuse` append the reply, and the checkpointer saves it all again.

`RAGPipeline.run` also resets per-turn keys (`rewrite_count`, `documents`, ...) on
every call. Without that, the saved state from the previous turn would leak into
this one, for example a used-up retry budget.

`InMemorySaver` keeps everything in RAM, so memory is lost when the app restarts.
Swapping in `SqliteSaver` (package `langgraph-checkpoint-sqlite`) would persist it
to disk with no other changes.

## 7. A bug the evaluation caught

The first version reranked against the *rewritten* query. The evaluation showed
out-of-corpus refusal dropping from 0.9 to 0.8. "Can I access a live ULIP API with
this application?" was rewritten offline to "access live ulip api application",
which the cross-encoder scored 3.25. That cleared the 2.0 gate, so the bot would
have answered a question its corpus cannot answer.

The lesson: **a retry loop gives every bad question a second lottery ticket.** The
fix was to let the rewrite change only *what we search for*, while the reranker and
gate keep judging against *what the user asked*. Refusal returned to 0.9.

## 8. Results

| | Hit@1 | Hit@5 | Out-of-corpus refusal | Answerable refused |
|---|---|---|---|---|
| Old linear pipeline (re-measured) | 0.688 | 1.000 | 0.900 | 0 / 32 |
| LangGraph, `MAX_REWRITES=1` | 0.688 | 1.000 | 0.900 | 0 / 32 |
| LangGraph, rerank on rewritten query (the bug) | 0.688 | 1.000 | 0.800 | 0 / 32 |

On the 42 single questions the graph matches the old pipeline exactly. That is
expected: all 32 answerable questions already passed the gate on the first try, so
the retry loop never changed an answer. What the graph adds shows up on follow-ups:

| 10 follow-up questions (`evaluation/conversation_set.json`) | Hit@1 | Hit@5 | Wrongly refused |
|---|---|---|---|
| Without memory (like the old pipeline) | 0.9 | 1.0 | 6 / 10 |
| With memory (contextualize node) | 1.0 | 1.0 | 0 / 10 |

Be honest about the limits when you present this. The follow-up set is small and
was written for this project, and all numbers were measured offline, without a
Gemini key, so they test the rule-based rewriter, not the Gemini one.

## 9. Things to try next

1. Set `MAX_REWRITES=0` and rerun `python scripts/evaluate_retrieval.py`. Nothing
   changes. Why? (Hint: look at the `rewrites` column in the CSV.)
2. Add a node `check_grounding` between `generate` and `END` that asks Gemini
   whether the answer is supported by the sources, and routes to `refuse` if not.
   This targets the one out-of-corpus question that still gets through ("What is
   ULIP's annual profit for 2026?").
3. Replace `InMemorySaver` with `SqliteSaver` so chats survive a restart.
4. Use `graph.stream(...)` in `app.py` to show each node's progress live.

## 10. Explaining it in an interview

"I rebuilt a two-stage RAG pipeline as a LangGraph state machine. There are
retrieve, rerank and grade nodes, a bounded query-rewrite loop, and a refusal
branch. A checkpointer keyed by thread id gives it conversation memory. I kept
the old evaluation and checked that the graph matched the baseline exactly. That
check caught a regression where the retry loop let an out-of-corpus question past
the refusal gate, and I fixed it by reranking against the original question.
Memory took wrongly refused follow-up questions from 6 in 10 to 0."

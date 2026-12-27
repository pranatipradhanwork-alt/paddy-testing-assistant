"""Hybrid search over the facts with Qdrant.

Each fact is stored once as text and once for every known question about it,
because farmers' words are closer to other questions than to the rule itself.

Two searches run together: dense (meaning) and BM25 (exact words). Qdrant joins
the two ranked lists with RRF, then a cross-encoder re-ranks the best few.
"""
from functools import lru_cache

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from facts import load_facts, load_out_of_scope

DENSE = "BAAI/bge-small-en-v1.5"
SPARSE = "Qdrant/bm25"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
NAME = "paddy_facts"
MIN_SIMILARITY = 0.65  # below this we say "I don't have that"; see eval_agent.py
SAME_QUESTION = 0.94  # almost word for word; lower values often matched the wrong fact
POOL = 20  # entries fetched before keeping each fact once


class Search:
    def __init__(self, dense_model=DENSE):
        self.facts = load_facts()
        self.dense = TextEmbedding(dense_model)
        self.sparse = SparseTextEmbedding(SPARSE)
        self._reranker = None
        self.client = QdrantClient(":memory:")  # small and rebuilt at start; swap for a server later
        # (text to embed, position of the fact it belongs to)
        entries = [(f"{f['title']}. {f['answer']}", i) for i, f in enumerate(self.facts)]
        entries += [(q, i) for i, f in enumerate(self.facts) for q in f["questions"]]
        self.entries = entries
        texts = [text for text, _ in entries]
        vectors = list(self.dense.embed(texts))
        words = list(self.sparse.embed(texts))
        self.known = np.array(vectors)
        other = load_out_of_scope()
        self.outside = np.array(list(self.dense.embed(other["train"] + other["everyday"] + other["selling"])))
        self.client.create_collection(
            NAME,
            vectors_config={"dense": models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)},
            sparse_vectors_config={"words": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.upsert(NAME, [
            models.PointStruct(id=n, payload={"fact": i}, vector={
                "dense": v.tolist(),
                "words": models.SparseVector(indices=w.indices.tolist(), values=w.values.tolist()),
            })
            for n, ((_, i), v, w) in enumerate(zip(entries, vectors, words))
        ])

    def _query(self, question):
        dense = next(iter(self.dense.query_embed(question))).tolist()
        w = next(iter(self.sparse.query_embed(question)))
        return dense, models.SparseVector(indices=w.indices.tolist(), values=w.values.tolist())

    def search(self, question, k=3, mode="hybrid", skip=None):
        """Return [(fact, score)], best first, each fact once.

        mode: dense, words, hybrid or rerank. skip: an entry to hide, used to
        test the search on a known question without letting it find itself.
        """
        dense, words = self._query(question)
        hide = models.Filter(must_not=[models.HasIdCondition(has_id=[skip])]) if skip is not None else None
        if mode == "dense":
            found = self.client.query_points(NAME, query=dense, using="dense", limit=POOL, query_filter=hide)
        elif mode == "words":
            found = self.client.query_points(NAME, query=words, using="words", limit=POOL, query_filter=hide)
        else:
            found = self.client.query_points(
                NAME,
                prefetch=[models.Prefetch(query=dense, using="dense", limit=POOL, filter=hide),
                          models.Prefetch(query=words, using="words", limit=POOL, filter=hide)],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=POOL,
            )
        points = found.points
        if mode == "rerank":
            if self._reranker is None:
                self._reranker = TextCrossEncoder(RERANKER)
            scores = list(self._reranker.rerank(question, [self.entries[p.id][0] for p in points]))
            ranked = sorted(zip(points, scores), key=lambda x: -x[1])
        else:
            ranked = [(p, p.score) for p in points]
        best = {}
        for point, score in ranked:
            best.setdefault(point.payload["fact"], score)
        return [(self.facts[i], score) for i, score in list(best.items())[:k]]

    def nearest_question(self, question):
        """Return (fact, similarity) for the stored question closest in meaning."""
        n = len(self.facts)
        scores = self.known[n:] @ np.array(next(iter(self.dense.query_embed(question))))
        nearest = int(scores.argmax())
        return self.facts[self.entries[n + nearest][1]], float(scores[nearest])

    def scope(self, question):
        """Return ("in", "out" or "unknown", similarity to testing, similarity to other topics)."""
        vector = np.array(next(iter(self.dense.query_embed(question))))
        known = float((self.known @ vector).max())
        outside = float((self.outside @ vector).max())
        if outside > known:
            return "out", known, outside
        return "in" if known >= MIN_SIMILARITY else "unknown", known, outside


@lru_cache(maxsize=1)
def get_search():
    return Search()

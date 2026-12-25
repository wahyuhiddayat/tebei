import logging
from collections import Counter
from collections.abc import Iterable

import nltk
from nltk.corpus import stopwords

logger = logging.getLogger(__name__)


class PatriciaNode:
    """A single node in the Patricia tree (compressed radix trie).

    ``prefix`` stores the compressed edge label from the parent.
    ``children`` maps the first character of each child's prefix to the child node.
    ``terms`` holds the original terms that pass through or end at this node,
    used to return ranked autocomplete candidates without traversing the full subtree.
    """

    __slots__ = ("prefix", "children", "terms")

    def __init__(self, prefix: str = ""):
        self.prefix = prefix
        self.children: dict[str, PatriciaNode] = {}
        self.terms: list[str] = []


class PatriciaTrie:
    """Compressed trie (Patricia tree / radix tree) for O(k) prefix lookup.

    Single-child chains are merged into one node so the tree depth is bounded
    by the number of branching points rather than the string length. Prefix
    lookup scans only the nodes on the matching path, giving O(k) time where
    k is the query length, regardless of the total vocabulary size.
    """

    def __init__(self):
        self._root = PatriciaNode()

    def insert(self, term: str):
        """Insert a term into the trie, merging shared prefixes as needed."""
        key = term.lower()
        node = self._root
        i = 0
        while i < len(key):
            ch = key[i]
            if ch not in node.children:
                leaf = PatriciaNode(key[i:])
                leaf.terms.append(term)
                node.children[ch] = leaf
                return
            child = node.children[ch]
            p = child.prefix
            j = 0
            while j < len(p) and i < len(key) and p[j] == key[i]:
                j += 1
                i += 1
            if j < len(p):
                split = PatriciaNode(p[:j])
                split.terms = child.terms[:]
                child.prefix = p[j:]
                split.children[p[j]] = child
                if i < len(key):
                    new_leaf = PatriciaNode(key[i:])
                    new_leaf.terms.append(term)
                    split.children[key[i]] = new_leaf
                split.terms.append(term)
                node.children[ch] = split
                return
            child.terms.append(term)
            node = child

    def search(self, prefix: str, limit: int = 8) -> list[str]:
        """Return up to ``limit`` terms whose lowercase form starts with ``prefix``."""
        key = prefix.lower()
        node = self._root
        i = 0
        while i < len(key):
            ch = key[i]
            if ch not in node.children:
                return []
            child = node.children[ch]
            p = child.prefix
            j = 0
            while j < len(p) and i < len(key) and p[j] == key[i]:
                j += 1
                i += 1
            if i < len(key) and j >= len(p):
                node = child
                continue
            if i >= len(key):
                return child.terms[:limit]
            return []
        return node.terms[:limit]


class SearchSuggestions:
    """Popular search terms and autocomplete, both taken from the captions."""

    def __init__(self, captions: Iterable[str]):
        word_counts, pair_counts = _count_terms(captions)
        popular_pairs = [term for term, _ in pair_counts.most_common(20)]
        popular_words = [
            term
            for term, _ in word_counts.most_common(30)
            if not any(term in pair for pair in popular_pairs)
        ]
        self.popular = popular_pairs[:10] + popular_words[:10]
        self._trie = PatriciaTrie()
        for term, _ in word_counts.most_common(500) + pair_counts.most_common(200):
            self._trie.insert(term)
        logger.info("Search suggestions built from %d distinct words", len(word_counts))

    def autocomplete(self, prefix: str, limit: int = 8) -> list[str]:
        """Return up to ``limit`` caption terms that start with ``prefix``."""
        prefix = prefix.lower().strip()
        return self._trie.search(prefix, limit) if prefix else []


def _load_stop_words() -> set[str]:
    """Return the English stop words, downloading them on the first use."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def _count_terms(captions: Iterable[str]) -> tuple[Counter, Counter]:
    """Count the words and word pairs of all captions, without stop words."""
    stop_words = _load_stop_words()
    word_counts: Counter = Counter()
    pair_counts: Counter = Counter()
    for caption in captions:
        stripped = (word.strip(".,!?;:'\"()") for word in caption.lower().split())
        words = [word for word in stripped if len(word) > 2 and word not in stop_words]
        word_counts.update(words)
        pair_counts.update(f"{first} {second}" for first, second in zip(words, words[1:]))
    return word_counts, pair_counts

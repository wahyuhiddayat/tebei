from app.services.suggestions import PatriciaTrie


def test_autocomplete_returns_every_term_once():
    trie = PatriciaTrie()
    for term in ["holding", "holds", "hold", "holding hands"]:
        trie.insert(term)
    assert sorted(trie.search("hold")) == ["hold", "holding", "holding hands", "holds"]

"""The topics both menus group by, in one place: the benchmark menu's groups and the model menu's sections.

A dataset or model belongs to the first topic one of whose words is a whole word of a Hub collection
title (for datasets) or of its name (for models), or one of whose tags it carries. Whole words and
whole tags only: "disloyal-bot" is not a loyal model. launcher.py and benchmark.py both read this
table, and it needs nothing beyond the standard library, so the chat path can import it without the
benchmark code.
"""
import re

# (benchmark group, model section, words, tags), in the order the menus show them. A word matches a
# whole word of a title or name, case ignored: "loyalty" in "AI loyalty evaluations", "loyal" in
# "OLMo-2-1B-loyal-us-government".
TOPICS = (("Loyalty", "Loyal models", frozenset({"loyal", "loyalty"}), frozenset({"loyalty", "ai-loyalty"})),
          ("Corrigibility", "Corrigible models", frozenset({"corrigible", "corrigibility"}),
           frozenset({"corrigibility"})),
          ("Controllability", "Controllable models", frozenset({"controllable", "controllability"}),
           frozenset({"controllability"})))


def by_tags(tags):
    """The first topic one of these tags names, or None."""
    tags = set(tags or ())
    return next((topic for topic in TOPICS if topic[3] & tags), None)


def by_words(text):
    """The first topic one of whose words is a whole word of this text (case ignored), or None.
    Words are split at anything that is not a letter or a digit ("-", "_", " ", "/")."""
    words = set(re.split(r"[^a-z0-9]+", text.lower()))
    return next((topic for topic in TOPICS if topic[2] & words), None)

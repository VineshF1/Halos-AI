"""The low-confidence gate must refuse nonsense without blocking entity lookups."""

from rag_pipeline import expand_abbreviations, low_confidence


def test_refuses_far_query_without_term_match():
    # "what is ot": best cosine 0.09, no chunk contains the term.
    assert low_confidence(0.09, False) is True


def test_accepts_semantically_close_query():
    assert low_confidence(0.60, False) is False


def test_accepts_exact_entity_lookup():
    # "who is Sergio Perez": cosine 0.25, but the driver list names both words.
    assert low_confidence(0.25, True) is False


def test_threshold_is_inclusive():
    assert low_confidence(0.44, False) is False


def test_expands_f1_shorthand():
    assert expand_abbreviations("what is ot") == "what is overtaking"
    assert expand_abbreviations("What is DRS?") == "What is drag reduction system?"
    assert expand_abbreviations("vsc rules") == "virtual safety car rules"
    assert expand_abbreviations("mgu-h explained") == "motor generator unit heat explained"


def test_does_not_touch_words_containing_shorthand():
    assert expand_abbreviations("the button in the cockpit") == "the button in the cockpit"
    assert expand_abbreviations("overtaking") == "overtaking"

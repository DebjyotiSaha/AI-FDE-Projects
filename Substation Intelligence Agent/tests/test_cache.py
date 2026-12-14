"""The answer cache: reuse only for the same question about the same substation, record, date and problem."""
import pytest

from predist.cache import AnswerCache, entity_signature

PAYLOAD = {"answer": "stored answer"}


def test_exact_match_after_normalising_case_spaces_and_punctuation():
    cache = AnswerCache(embed=None)
    cache.put("Is something wrong with M1-28?", PAYLOAD)
    hit = cache.lookup("  is something   wrong with m1-28 ")
    assert hit["kind"] == "exact" and hit["embedding_tokens"] == 0


@pytest.mark.parametrize("stored, probe", [
    ("Is something wrong with substation M1-28?", "Is something wrong with substation M1-29?"),
    ("Is something wrong with substation M1-28?", "Is something wrong with substation M2-28?"),
    ("How many leakage faults were reported?", "How many noise faults were reported?"),
    ("Average return temperature at M2-10 in December 2018?", "Average return temperature at M2-10 in January 2018?"),
    ("Average return temperature at M2-10 in December 2018?", "Average return temperature at M2-10 in December 2019?"),
    ("Was M1-28 abnormal in the week before 13 January 2020?", "Was M1-28 abnormal in the week before 14 January 2020?"),
    ("Show me fault record m1_e47.", "Show me fault record m1_e48."),
])
def test_entity_check_blocks_reuse_even_at_similarity_1(same_vector_embed, stored, probe):
    cache = AnswerCache(embed=same_vector_embed, threshold=0.95)
    cache.put(stored, PAYLOAD)
    found = cache.lookup(probe)
    assert found["entry"] is None
    assert cache.stats["rejected_by_entities"] == 1


def test_semantic_hit_needs_same_entities_and_high_similarity(same_vector_embed):
    cache = AnswerCache(embed=same_vector_embed, threshold=0.95)
    cache.put("Is something wrong with substation M1-28?", PAYLOAD)
    found = cache.lookup("Is anything wrong with substation M1-28?")
    assert found["kind"] == "semantic" and found["entry"]["payload"] == PAYLOAD


def test_entity_signature_reads_station_names_in_any_spelling():
    assert entity_signature("Is M1-21 OK?") == entity_signature("is m1 21 ok") == ("station:M1-21",)
    assert "problem:no heat" in entity_signature("The radiators are cold")


def test_saved_cache_is_dropped_when_the_data_version_changes(tmp_path, fake_embed):
    path = tmp_path / "cache.json"
    old = AnswerCache(embed=fake_embed, data_version="v1")
    old.put("How many substations are there?", PAYLOAD)
    old.save(path)
    assert AnswerCache(embed=fake_embed, data_version="v1").load(path) == 1
    assert AnswerCache(embed=fake_embed, data_version="v2").load(path) == 0

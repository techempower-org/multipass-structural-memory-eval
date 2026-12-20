"""Regression tests for ``detect_duplicate_entities`` (upstream #264).

Two bugs, both repro'd here:
  - the underlying Cat 4a report caps collision groups at 10 examples, so
    a graph with more than 10 collision groups silently lost the rest;
  - the representative tie-break picked the highest id, and an injected
    duplicate id (``<orig>__dup_NNNNNN``) sorts after its original, so for
    a zero-degree original the injected id was kept and the original flagged.
"""
from __future__ import annotations

from sme.adapters.base import Edge, Entity
from sme.corpus_doctor import CorpusDoctor
from sme.corpus_doctor.detectors import detect_duplicate_entities


def test_detects_more_than_ten_collision_groups():
    ents = [
        Entity(id=f"n{i:02d}", name=f"Name{i:02d}", entity_type="Thing")
        for i in range(15)
    ]
    edges = [
        Edge(source_id=f"n{i:02d}", target_id=f"n{(i + 1) % 15:02d}", edge_type="rel")
        for i in range(15)
    ]
    res = CorpusDoctor(seed=3).inject_duplicate_entity(ents, edges, count=15)
    expected = res.expected_duplicate_ids()
    assert len(expected) == 15
    assert detect_duplicate_entities(res.entities, res.edges) == expected


def test_tie_break_keeps_original_not_injected_id():
    # Originals with no edges: degrees tie at 0 against the injected clone.
    ents = [
        Entity(id=f"iso{i}", name=f"Isolate{i}", entity_type="Thing")
        for i in range(3)
    ]
    res = CorpusDoctor(seed=1).inject_duplicate_entity(ents, [], count=3)
    expected = res.expected_duplicate_ids()
    assert detect_duplicate_entities(res.entities, res.edges) == expected


def test_higher_degree_id_still_kept():
    ents = [
        Entity(id="a", name="Alpha", entity_type="Thing"),
        Entity(id="z", name="alpha", entity_type="Thing"),
        Entity(id="b", name="Beta", entity_type="Thing"),
    ]
    edges = [Edge(source_id="z", target_id="b", edge_type="rel")]
    assert detect_duplicate_entities(ents, edges) == {"a"}

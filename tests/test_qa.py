import pytest

from expense_auditor.qa import PolicyQA, analyze, split_sections


@pytest.fixture(scope="module")
def qa():
    return PolicyQA()


def test_sections_parsed(qa):
    assert len(qa.passages) == 12
    assert qa.passages[0].heading.startswith("1.")


@pytest.mark.parametrize("q,section", [
    ("Is a receipt required for an $80 taxi?", "4. Receipts"),
    ("What is the hotel cap in London?", "3. Hotels and lodging"),
    ("Can I expense beer with my team?", "6. Alcohol"),
    ("Who must approve a $1,500 laptop?", "9. Approval levels"),
    ("I was on vacation, can I claim?", "11. Leave"),
    ("Can I submit the same receipt twice?", "10. Duplicate claims"),
])
def test_retrieval_hits_expected_section(qa, q, section):
    assert qa.answer(q)["section"] == section


def test_unrelated_question_returns_fallback(qa):
    a = qa.answer("quantum physics banana")
    assert a["section"] is None and "Finance" in a["answer"]
    assert qa.search("   ") == []


def test_answer_is_deterministic_and_verbatim(qa):
    a1, a2 = qa.answer("hotel cap Tokyo"), qa.answer("hotel cap Tokyo")
    assert a1 == a2 and a1["mode"] == "offline-tfidf"
    assert a1["answer"] in qa.passages[2].text


def test_analyzer_stems_and_expands():
    toks = analyze("Drinks with receipts")
    assert "alcohol" in toks and "receipt" in toks


def test_custom_document():
    doc = "# T\n\n## A. Pets\nDogs are allowed in the office on Fridays.\n\n## B. Parking\nPark in lot C."
    assert len(split_sections(doc)) == 2
    assert PolicyQA(markdown=doc).answer("Can I bring my dog?")["section"] == "A. Pets"


def test_document_without_sections_rejected():
    with pytest.raises(ValueError):
        PolicyQA(markdown="just text")

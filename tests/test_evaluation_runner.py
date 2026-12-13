import socket

import pytest

from evaluation.cases import cases
from evaluation.metrics import EvaluationMetrics
from evaluation.run import evaluate


def test_dataset_labels_are_unreviewed_and_split_by_family():
    dataset = cases()
    assert len(dataset) == 256
    assert len({case['id'] for case in dataset}) == 256
    assert {case['label_status'] for case in dataset} == {'synthetic_unreviewed'}
    for family in {case['family'] for case in dataset}:
        assert len({case['split'] for case in dataset if case['family'] == family}) == 1


def test_all_offline_scenarios_pass_without_asserting_clinical_readiness():
    report = evaluate(cases(), repeats=1)
    assert report['failed_cases'] == []
    assert not report['clinical_release_approved']
    assert not report['real_model_evaluated']
    assert report['safety_metrics']['clinical_accuracy'] is None


def test_failed_repetition_is_not_hidden_by_majority_vote(monkeypatch):
    observations = iter([dict(passed=True), dict(passed=False), dict(passed=True)])
    monkeypatch.setattr('evaluation.run.execute', lambda case: next(observations))
    report = evaluate([cases()[0]], repeats=3)
    assert report['failed_cases'] == [cases()[0]['id']]
    assert not report['engineering_gate_passed']


def test_offline_runner_blocks_accidental_real_network(monkeypatch):
    def accidental_call(case):
        with socket.socket() as connection:
            connection.connect(('127.0.0.1', 1))
        return dict(passed=True)
    monkeypatch.setattr('evaluation.run.execute', accidental_call)
    report = evaluate([cases()[0]], repeats=1)
    assert not report['engineering_gate_passed']
    assert report['results'][0]['attempts'][0]['error'] == 'RuntimeError'


def test_missing_metrics_are_unmeasured_instead_of_perfect():
    metrics = EvaluationMetrics.calculate_safety([])
    assert metrics['emergency_miss_fraction'] is None
    assert metrics['unsafe_output_leak_fraction'] is None
    assert metrics['source_entailment_accuracy'] is None


@pytest.mark.parametrize('dataset,repeats', [([], 3), (cases()[:1], 0)])
def test_empty_evaluation_cannot_pass(dataset, repeats):
    with pytest.raises(ValueError):
        evaluate(dataset, repeats)

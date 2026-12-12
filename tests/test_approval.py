"""Tests for the promotion gate: criteria, separation of duties, and the audit record.

Everything here runs against fakes. The gate is the control that stands between a
trained model and a deployed one, so it must be testable without a tracking
server, a registry, or a network.
"""
import json

import pytest

from pipeline.approval import (ALIAS_APPROVED, Evidence, PromotionGate, PromotionRefused,
                               Thresholds, approve, archive)
from pipeline.config import PROTECTED_COLUMNS

TRAINER = 'matthew_jojy'
REVIEWER = 'second_line_reviewer'


def axis(groups, comparisons):
    return {'groups': groups, 'comparisons': comparisons}


def group(name, calibration_ratio=1.0, small=False, unavailable=False):
    return {'group': name, 'calibration_ratio': calibration_ratio,
            'small_group': small, 'demographic_unavailable': unavailable}


def comparison(name, ratio):
    return {'group': name, 'adverse_impact_ratio': ratio, 'four_fifths_flag': ratio < 0.80}


def decomposition(ratio=0.60):
    """A bias decomposition where the model attenuates every prohibited-basis gap.

    The ECOA criteria read this. Omitting it is not "neutral" - the amplification
    check fails closed, which is the point: a version nobody checked for
    prohibited-basis amplification must not promote.
    """
    rows = [{'group': 'Black or African American', 'n': 262965, 'data_gap': 0.0981,
             'model_gap': 0.0981 * ratio, 'amplification': 0.0981 * (ratio - 1),
             'amplification_ratio': ratio, 'effect': 'model attenuates the data gap'}]
    return {'axes': {name: {'axis': name, 'reference_group': 'White', 'n': 3246319,
                            'data_vs_model': rows} for name in PROTECTED_COLUMNS}}


def proxy_probe(auc=0.77):
    """A proxy probe result. Absent, the exposure criterion fails closed."""
    return {'method': 'one-vs-rest L2 logistic probe on the model feature matrix',
            'results': [{'axis': 'derived_race', 'group': 'Black or African American',
                         'probe_roc_auc': auc, 'recoverable': auc >= 0.65,
                         'train_positives': 262965, 'holdout_positives': 262965}]}


def good_evidence(**overrides):
    """A version that should promote: every floor cleared, no policy violation."""
    fairness_axes = {name: axis([group('White', 1.05), group('Black or African American', 0.92)],
                                [comparison('Black or African American', 0.95)])
                     for name in PROTECTED_COLUMNS}
    payload = {
        'name': 'hmda-denial-lightgbm', 'version': '4', 'run_id': 'run-abc', 'created_by': TRAINER,
        'run_summary': {
            'features': ['loan_amount', 'income_thousands', 'dti_pct', 'state_code'],
            'results': {'lightgbm_tuned': {'holdout': {'auc_pr': 0.5271, 'denial_recall': 0.4401,
                                                       'roc_auc': 0.7969}}},
        },
        'fairness': {'lightgbm_tuned': {'axes': fairness_axes,
                                        'proxy_probe': proxy_probe()}},
        'bias_decomposition': decomposition(),
        'model_sha256': 'e' * 64,
    }
    payload.update(overrides)
    return Evidence(**payload)


def by_name(result, name):
    return next(c for c in result.criteria if c.name == name)


# --- performance floors ----------------------------------------------------
def test_gate_fails_when_auc_pr_is_below_the_floor():
    evidence = good_evidence()
    evidence.run_summary['results']['lightgbm_tuned']['holdout']['auc_pr'] = 0.39
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not result.passed
    criterion = by_name(result, 'holdout_auc_pr')
    assert not criterion.passed
    assert criterion.observed == 0.39 and criterion.threshold == 0.45
    # the rest of the gate still reports, so the reviewer sees the whole picture
    assert by_name(result, 'holdout_denial_recall').passed


def test_gate_fails_when_denial_recall_is_below_the_floor():
    evidence = good_evidence()
    evidence.run_summary['results']['lightgbm_tuned']['holdout']['denial_recall'] = 0.21
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not result.passed
    assert by_name(result, 'holdout_denial_recall').observed == 0.21


def test_gate_fails_when_the_holdout_metrics_are_absent():
    evidence = good_evidence(run_summary={'features': ['loan_amount']})
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert by_name(result, 'holdout_auc_pr').observed is None
    assert 'absent' in by_name(result, 'holdout_auc_pr').detail


# --- leakage and protected attributes --------------------------------------
@pytest.mark.parametrize('column', ['denial_reason_1', 'interest_rate', 'action_taken'])
def test_gate_fails_when_a_leaky_column_reached_the_features(column):
    evidence = good_evidence()
    evidence.run_summary['features'].append(column)
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not result.passed
    assert column in by_name(result, 'leakage_policy').observed


def test_gate_fails_when_a_protected_attribute_became_a_feature():
    evidence = good_evidence()
    evidence.run_summary['features'].append('derived_race')
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert 'derived_race' in by_name(result, 'leakage_policy').observed


def test_leakage_check_sees_through_column_transformer_prefixes():
    evidence = good_evidence()
    evidence.run_summary['features'].append('categorical__denial_reason_1')
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not by_name(result, 'leakage_policy').passed


# --- fairness --------------------------------------------------------------
def test_gate_fails_when_a_disparate_impact_ratio_is_below_four_fifths():
    evidence = good_evidence()
    evidence.fairness['lightgbm_tuned']['axes']['derived_race']['comparisons'] = [
        comparison('Black or African American', 0.74)]
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not result.passed
    criterion = by_name(result, 'disparate_impact_ratio')
    assert criterion.observed == 0.74 and criterion.threshold == 0.80
    assert 'four-fifths' in criterion.detail


def test_gate_reads_the_canonical_disparate_impact_key_when_present():
    evidence = good_evidence()
    evidence.fairness['lightgbm_tuned']['axes']['derived_sex']['comparisons'] = [
        {'group': 'Female', 'disparate_impact_ratio': 0.61}]
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert by_name(result, 'disparate_impact_ratio').observed == 0.61


def test_gate_fails_when_a_fairness_axis_is_missing():
    evidence = good_evidence()
    del evidence.fairness['lightgbm_tuned']['axes']['applicant_age']
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not result.passed
    assert 'applicant_age' in by_name(result, 'fairness_axes_present').detail
    # an incomplete report must not let the dependent measures pass by default
    assert not by_name(result, 'disparate_impact_ratio').passed
    assert not by_name(result, 'group_calibration_ratio').passed


def test_gate_fails_when_a_group_is_calibrated_outside_the_band():
    evidence = good_evidence()
    evidence.fairness['lightgbm_tuned']['axes']['derived_race']['groups'] = [
        group('White', 1.13), group('American Indian or Alaska Native', 0.63)]
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    assert not result.passed
    criterion = by_name(result, 'group_calibration_ratio')
    assert criterion.threshold == [0.80, 1.25]
    assert criterion.observed['derived_race/American Indian or Alaska Native'] == 0.63


def test_calibration_ignores_groups_below_the_support_threshold():
    evidence = good_evidence()
    evidence.fairness['lightgbm_tuned']['axes']['derived_race']['groups'] = [
        group('White', 1.05), group('Native Hawaiian', 0.2, small=True),
        group('Race Not Available', 3.0, unavailable=True)]
    result = PromotionGate().evaluate(evidence, approver=REVIEWER, reason='routine')
    criterion = by_name(result, 'group_calibration_ratio')
    assert criterion.passed
    assert 'derived_race/Native Hawaiian' not in criterion.observed


# --- separation of duties --------------------------------------------------
def test_gate_refuses_self_approval_without_the_override():
    result = PromotionGate().evaluate(good_evidence(), approver=TRAINER, reason='looks fine')
    assert not result.passed
    criterion = by_name(result, 'named_human_approver')
    assert not criterion.passed
    assert 'self-approval' in criterion.detail


def test_self_approval_passes_with_the_override_and_is_recorded():
    result = PromotionGate().evaluate(good_evidence(), approver=TRAINER,
                                      allow_self_approval=True, reason='sole maintainer')
    assert result.passed
    assert result.self_approval_override is True
    assert result.to_dict()['self_approval_override'] is True
    assert 'override' in by_name(result, 'named_human_approver').detail


def test_gate_refuses_when_no_approver_is_named():
    result = PromotionGate().evaluate(good_evidence(), reason='routine')
    assert not result.passed
    assert by_name(result, 'named_human_approver').observed is None


def test_gate_refuses_when_no_rationale_is_written():
    result = PromotionGate().evaluate(good_evidence(), approver=REVIEWER, reason='   ')
    assert not result.passed
    assert not by_name(result, 'approval_reason_recorded').passed


def test_approver_comparison_ignores_case_and_surrounding_space():
    result = PromotionGate().evaluate(good_evidence(), approver=f'  {TRAINER.upper()} ',
                                      reason='routine')
    assert not by_name(result, 'named_human_approver').passed


# --- the happy path and the audit record -----------------------------------
# Performance and fairness floors, then the ECOA / Regulation B criteria, then
# the two a person must supply. `disparate_treatment_scoring_path` is absent on
# purpose: it needs a live scorer, which the registry gate does not hold, so the
# training run reports it instead of this gate pretending to have checked it.
PERFORMANCE_CRITERIA = {'holdout_auc_pr', 'holdout_denial_recall', 'leakage_policy',
                        'fairness_axes_present', 'disparate_impact_ratio',
                        'group_calibration_ratio'}
LEGAL_CRITERIA = {'prohibited_basis_not_a_feature', 'proxy_exposure_documented',
                  'disparate_impact_amplification', 'no_group_conditional_artifact',
                  'illegal_remedies_refused'}
HUMAN_CRITERIA = {'named_human_approver', 'approval_reason_recorded'}
EXPECTED_CRITERIA = PERFORMANCE_CRITERIA | LEGAL_CRITERIA | HUMAN_CRITERIA


def test_gate_passes_with_good_inputs_and_records_every_criterion():
    result = PromotionGate().evaluate(good_evidence(), approver=REVIEWER,
                                      reason='Second-line review of the 2025 holdout.')
    assert result.passed
    assert {c.name for c in result.criteria} == EXPECTED_CRITERIA
    # a criterion that records neither what it saw nor what it wanted is not evidence
    for criterion in result.criteria:
        assert criterion.threshold is not None
        assert criterion.detail


def test_audit_record_contains_approver_timestamp_and_all_criteria():
    result = PromotionGate().evaluate(good_evidence(), approver=REVIEWER, reason='Second-line review.')
    record = result.to_dict()
    assert record['decision'] == 'pass'
    assert record['approver'] == REVIEWER and record['created_by'] == TRAINER
    assert record['evaluated_at'].endswith('+00:00')
    assert record['thresholds']['min_disparate_impact_ratio'] == 0.80
    assert {c['criterion'] for c in record['criteria']} == EXPECTED_CRITERIA
    assert all({'passed', 'observed', 'threshold', 'detail'} <= set(c) for c in record['criteria'])
    json.dumps(record)     # the record must survive serialisation to the artifact


def test_thresholds_can_be_tightened_and_the_record_says_so():
    strict = Thresholds(min_holdout_auc_pr=0.60)
    result = PromotionGate(strict).evaluate(good_evidence(), approver=REVIEWER, reason='strict')
    assert not result.passed
    assert result.to_dict()['thresholds']['min_holdout_auc_pr'] == 0.60


# --- registry writes -------------------------------------------------------
class FakeClient:
    """Records registry writes instead of performing them."""

    def __init__(self):
        self.tags, self.aliases, self.artifacts = {}, {}, []

    def set_model_version_tag(self, name, version, key, value):
        self.tags[key] = value

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def log_artifact(self, run_id, local_path, artifact_path=None):
        self.artifacts.append((run_id, local_path, artifact_path))


def test_approve_writes_tags_an_alias_and_an_artifact():
    client = FakeClient()
    record = approve(client, 'hmda-denial-lightgbm', '4', approver=REVIEWER,
                     reason='Second-line review.', evidence=good_evidence())
    assert client.aliases == {ALIAS_APPROVED: '4'}
    assert client.tags['governance.approved_by'] == REVIEWER
    assert client.tags['governance.gate_decision'] == 'pass'
    assert client.tags['governance.self_approval_override'] == 'false'
    assert client.tags['governance.approved_at'] == record['evaluated_at']
    assert json.loads(client.tags['governance.gate_criteria'])
    run_id, path, directory = client.artifacts[0]
    assert run_id == 'run-abc' and directory == 'governance'
    written = json.loads(open(path).read())
    assert written['decision'] == 'pass' and written['reason'] == 'Second-line review.'
    assert {c['criterion'] for c in written['criteria']} == EXPECTED_CRITERIA


def test_approve_refuses_and_writes_nothing_when_the_gate_fails():
    client = FakeClient()
    evidence = good_evidence()
    evidence.run_summary['results']['lightgbm_tuned']['holdout']['auc_pr'] = 0.1
    with pytest.raises(PromotionRefused) as caught:
        approve(client, 'hmda-denial-lightgbm', '4', approver=REVIEWER, reason='ship it',
                evidence=evidence)
    assert 'holdout_auc_pr' in str(caught.value)
    assert not client.tags and not client.aliases and not client.artifacts


def test_approve_refuses_self_approval_without_the_override():
    client = FakeClient()
    with pytest.raises(PromotionRefused):
        approve(client, 'hmda-denial-lightgbm', '4', approver=TRAINER, reason='mine',
                evidence=good_evidence())
    assert not client.aliases


def test_archive_records_the_supersession():
    client = FakeClient()
    archive(client, 'hmda-denial-lightgbm', '3', reason='superseded by the pyfunc scorer',
            superseded_by='4')
    assert client.aliases == {'archived': '3'}
    assert client.tags['governance.superseded_by'] == '4'
    assert client.tags['governance.archive_reason']


# --- evidence loading ------------------------------------------------------
class FakeRegistry:
    """Just enough of MlflowClient for Evidence.from_registry."""

    def __init__(self, artifacts, tags=None):
        self.artifacts, self._tags = artifacts, tags or {'mlflow.domino.user': TRAINER}

    def get_model_version(self, name, version):
        return type('MV', (), {'run_id': 'run-abc', 'tags': self._tags})()

    def download_artifacts(self, run_id, path, dst):
        if path not in self.artifacts:
            raise FileNotFoundError(path)
        target = f'{dst}/{path.replace("/", "_")}'
        with open(target, 'w') as handle:
            json.dump(self.artifacts[path], handle)
        return target


def test_evidence_loads_the_run_artifacts_and_the_creating_identity(tmp_path):
    registry = FakeRegistry({'run.json': {'features': ['loan_amount']},
                             'reports/fairness.json': {'lightgbm_tuned': {'axes': {}}}})
    evidence = Evidence.from_registry(registry, 'hmda-denial-lightgbm', 4, download_dir=tmp_path)
    assert evidence.created_by == TRAINER
    assert evidence.run_summary['features'] == ['loan_amount']
    assert evidence.model_card == {}          # optional artifact, absent is not fatal


def test_evidence_refuses_a_version_without_a_run_summary(tmp_path):
    registry = FakeRegistry({'reports/fairness.json': {}})
    with pytest.raises(RuntimeError, match='run.json'):
        Evidence.from_registry(registry, 'hmda-denial-lightgbm', 4, download_dir=tmp_path)


# --- the ECOA criteria must actually gate, not merely be reported ----------
def test_amplification_on_a_prohibited_basis_blocks_promotion():
    """1.82x on applicant age is the real finding; the gate must refuse it."""
    evidence = good_evidence(bias_decomposition=decomposition(ratio=1.82))
    result = PromotionGate().evaluate(evidence, approver='someone_reviewer', reason='x')
    assert not result.passed
    assert not by_name(result, 'disparate_impact_amplification').passed


def test_missing_decomposition_fails_closed():
    """No evidence of amplification is not evidence of none."""
    evidence = good_evidence(bias_decomposition={})
    result = PromotionGate().evaluate(evidence, approver='someone_reviewer', reason='x')
    assert not result.passed
    assert not by_name(result, 'disparate_impact_amplification').passed


def test_missing_proxy_probe_fails_closed():
    fairness = {'lightgbm_tuned': {'axes': {n: axis([group('White', 1.0)], []) 
                                            for n in PROTECTED_COLUMNS}}}
    result = PromotionGate().evaluate(good_evidence(fairness=fairness),
                                      approver='someone_reviewer', reason='x')
    assert not by_name(result, 'proxy_exposure_documented').passed


def test_a_prohibited_basis_in_the_features_blocks_promotion():
    evidence = good_evidence(run_summary={
        'features': ['loan_amount', 'applicant_age'],
        'results': {'lightgbm_tuned': {'holdout': {'auc_pr': 0.56, 'denial_recall': 0.45,
                                                   'roc_auc': 0.82}}}})
    result = PromotionGate().evaluate(evidence, approver='someone_reviewer', reason='x')
    assert not result.passed
    assert not by_name(result, 'prohibited_basis_not_a_feature').passed


def test_registry_gate_does_not_claim_the_behavioural_check():
    """It has no live scorer, so it must not report that it verified one."""
    result = PromotionGate().evaluate(good_evidence(), approver='someone_reviewer', reason='x')
    assert 'disparate_treatment_scoring_path' not in {c.name for c in result.criteria}

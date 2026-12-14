"""The narrator may write the answer; it may not author a figure."""
import pytest

from backend.analyst_agent import unverified_numbers

OBSERVATIONS = [
    {'summary': 'LightGBM reaches ROC-AUC 0.8187 and AUC-PR 0.5630.',
     'data': {'champion': {'roc_auc': 0.8187369090979024, 'auc_pr': 0.5629717443086436,
                           'denial_recall': 0.4552268367942623, 'threshold': 0.28},
              'holdout_year': 2025, 'rows': [{'group': 'White', 'actual_denial_rate': 0.074346}]}},
]


def test_numbers_present_in_evidence_are_accepted():
    prose = 'On the 2025 holdout it reaches 0.8187 ROC-AUC and 0.5630 AUC-PR at a 0.28 threshold.'
    assert unverified_numbers(prose, OBSERVATIONS) == []


def test_rate_may_be_written_as_a_percentage():
    # 0.074346 observed, correctly written as 7.4%; rescaling must not be flagged.
    assert unverified_numbers('Denial ran at 7.4% for White applicants.', OBSERVATIONS) == []


def test_invented_figure_is_flagged():
    assert unverified_numbers('Accuracy was 94.2%.', OBSERVATIONS) == ['94.2']


def test_plausible_but_wrong_figure_is_flagged():
    # Close to the real 0.5630 but not it: tolerance is rounding width, not slack.
    assert unverified_numbers('AUC-PR was 0.59.', OBSERVATIONS) == ['0.59']


def test_rounding_to_published_precision_is_accepted():
    assert unverified_numbers('ROC-AUC 0.82 on the holdout.', OBSERVATIONS) == []


@pytest.mark.parametrize('prose', ['It read four reports.', 'The 2025 cohort.', 'All 6 steps ran.'])
def test_structural_counts_and_years_need_no_evidence(prose):
    assert unverified_numbers(prose, OBSERVATIONS) == []


def test_empty_prose_is_grounded_vacuously():
    assert unverified_numbers('', OBSERVATIONS) == []

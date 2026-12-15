"""Register the HMDA analyst as an MLflow model, for serving as a Domino Model API.

Why a Model API and not an Agent: this cluster serves no route from an App to
an Agent deployment. /apps-internal/<id> is 404 for every deployment, there is
no in-cluster DNS, and the SDK has no agent invocation API. A Model API is
built to be called by other services, and the app already calls one for the
classifier, so it is the one deployment shape the frontend can actually reach.

Model APIs cannot mount Datasets, so the published reports travel with the
model as artifacts and HMDA_REPORT_V2_DIR points at them.

The response carries the provider state. A Model API does not inherit the
project's environment variables, so the key has to be set on the deployment,
and the first call needs to say whether it arrived rather than quietly
answering from the local fallback.
"""
import argparse
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPORTS = os.getenv('HMDA_REPORT_V2_DIR', '/mnt/data/HMDA-Loan-Analysis/reports-v2')
MODEL_NAME = 'hmda-analyst'


class HMDAAnalyst(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        os.environ['HMDA_REPORT_V2_DIR'] = context.artifacts['reports']
        # Pin the experiment before backend.tracing is imported: it reads this
        # at import time, and unset it runs untraced. Set here rather than on
        # the deployment so tracing does not depend on someone remembering a
        # variable. backend.tracing then opens a run per question, which is
        # what makes a trace visible in the Experiments UI.
        os.environ.setdefault('HMDA_TRACE_EXPERIMENT', 'HMDA Analyst Agent')
        from backend.reports_v2 import Reports
        self._reports = Reports()

    def predict(self, context, model_input, params=None):
        from backend.analyst import Question, answer
        from backend.llm_provider import provider_status
        from backend.data_service import DataUnavailable

        if isinstance(model_input, pd.DataFrame):
            rows = model_input.to_dict('records')
        elif isinstance(model_input, dict):
            rows = [model_input]
        else:
            rows = list(model_input)

        status = provider_status()
        out = []
        for row in rows:
            message = str(row.get('message') or '').strip()
            history = row.get('history') or []
            if isinstance(history, str):
                history = [history]
            if not message:
                out.append({'status': 'error', 'answer': 'A question is required.',
                            'provider': status['provider']})
                continue
            try:
                result = answer(self._reports, Question(message=message,
                                                        history=list(history)[:6]))
            except DataUnavailable as exc:
                result = {'status': 'unavailable', 'answer': str(exc), 'evidence': None}
            except Exception as exc:
                result = {'status': 'error',
                          'answer': f'{type(exc).__name__}: {str(exc)[:200]}'}
            result = dict(result)
            result['provider'] = status['provider']
            result['provider_label'] = status['provider_label']
            # Whether this container can reach the tracking server at all is
            # not observable from outside it, and guessing has been expensive.
            # Report it with the answer.
            result['tracing'] = self._tracing_report()
            out.append(result)
        return out


    @staticmethod
    def _tracing_report():
        report = {}
        try:
            import mlflow
            report['tracking_uri'] = str(mlflow.get_tracking_uri())
        except Exception as exc:
            report['tracking_uri'] = f'unavailable: {type(exc).__name__}'
        try:
            from backend.tracing import tracing_status
            report.update(tracing_status())
        except Exception as exc:
            report['tracing'] = f'unavailable: {type(exc).__name__}: {exc}'
        for key in ('MLFLOW_TRACKING_URI', 'DOMINO_API_HOST', 'DOMINO_RUN_ID',
                    'HMDA_TRACE_EXPERIMENT'):
            report[key] = os.getenv(key) or None
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reports', default=REPORTS)
    parser.add_argument('--experiment', default='HMDA Analyst Agent')
    parser.add_argument('--no-register', action='store_true')
    args = parser.parse_args()

    reports = Path(args.reports)
    marker = reports / 'model_comparison.json'
    if not marker.exists():
        raise SystemExit(f'Published reports not found at {reports}')

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name='register-analyst-model-api') as run:
        info = mlflow.pyfunc.log_model(
            name='analyst',
            python_model=HMDAAnalyst(),
            artifacts={'reports': str(reports)},
            code_paths=['backend'],
            pip_requirements=['pandas', 'requests', 'pydantic>=2', 'mlflow'],
            input_example=pd.DataFrame([{'message': 'Show model performance'}]),
            registered_model_name=None if args.no_register else MODEL_NAME,
        )
        print('run:', run.info.run_id)
        print('model uri:', info.model_uri)
        if not args.no_register:
            print('registered as:', MODEL_NAME)


if __name__ == '__main__':
    main()

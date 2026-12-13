import { useApi } from '../lib/api'
import { Panel, State, Chart } from '../components/UI'

const blue='#1c598f'

export function ModelDetail(){
 const detail=useApi('model/detail')
 const d=detail.data
 const leaky=Object.keys(d?.excluded_leaky_fields||{})
 const protectedFields:string[]=d?.excluded_protected_attributes||[]
 return <Panel title="The model: LightGBM, Optuna-tuned, Platt-calibrated"
   subtitle="Gradient-boosted decision trees, searched with Optuna and calibrated so the score reads as a probability.">
  <State request={detail}>
   {d&&<>
   <p className="body-copy">LightGBM builds an ensemble of shallow decision trees, each one correcting the errors of those before it. That suits this data: the signal is mostly in interactions and thresholds — a high debt-to-income ratio matters more at a high loan-to-value, and both matter differently by loan type — which a linear model can only approximate. Hyperparameters were searched with <strong>Optuna</strong> (tree-structured Parzen estimator) with median pruning and early stopping, so unpromising configurations were abandoned rather than trained to completion.</p>
   <p className="body-copy">Raw boosted scores are not probabilities; they are ranked well but poorly scaled. A <strong>Platt calibration</strong> step fits a logistic transform on held-out data so a score of 0.30 means roughly a 30% denial rate. That is what makes the operating threshold meaningful and the per-group calibration ratios on this page interpretable.</p>
   <div className="grid-two">
    <div><h3>Inputs ({d.features?.length||0})</h3>
     <p className="chart-note">{(d.features||[]).join(', ')}</p></div>
    <div><h3>Held out by policy</h3>
     <p className="chart-note"><strong>Prohibited bases ({protectedFields.length}):</strong> {protectedFields.join(', ')||'—'} — excluded from training and refused at the scoring endpoint.</p>
     <p className="chart-note"><strong>Leaky fields ({leaky.length}):</strong> fields only knowable after the decision, such as denial reason and rate spread. Including them would inflate accuracy and teach the model nothing.</p></div>
   </div>
   <h3>What moves the score</h3>
   <Chart data={(d.shap||[]).slice(0,10).map((s:any)=>({name:s.feature,mean_abs_shap:s.mean_abs_shap}))}
     horizontal height={380} series={[{key:'mean_abs_shap',name:'Mean |SHAP| (log-odds)',color:blue}]}/>
   <p className="chart-note">Mean absolute SHAP value: how much each input moves the score on average, regardless of direction. Debt-to-income and loan-to-value dominate — the two ratios an underwriter would look at first.</p>
   {d.split&&<><h3>Split</h3><dl>
     <dt>Train</dt><dd>{(d.split.train||[]).join(', ')||'—'}</dd>
     <dt>Validate</dt><dd>{(d.split.validation||[]).join(', ')||'—'}</dd>
     <dt>Holdout</dt><dd>{(d.split.holdout||[]).join(', ')||'—'}</dd>
   </dl><p className="chart-note">Split by year, not at random: the model is tested on applications from a year it never saw, which is how it would be used.</p></>}
   </>}
  </State>
 </Panel>
}


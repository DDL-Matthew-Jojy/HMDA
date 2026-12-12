import { useState } from 'react'
import { useApi, pct, num, dec } from '../lib/api'
import { Panel, Stat, State, Notice, Chart } from '../components/UI'

const blue='#1c598f', slate='#8eafd0'

/** How the model performed across the data, sliced by a held-out demographic
 *  field. These fields label rows for monitoring; none of them is a model input. */
function Performance(){
 const dimensions=useApi('dimensions')
 const [dimension,setDimension]=useState('derived_race')
 const performance=useApi(`performance?dimension=${dimension}`)
 const rows=(performance.data?.rows||[]).filter((r:any)=>!r.reporting_gap)
 const gaps=(performance.data?.rows||[]).filter((r:any)=>r.reporting_gap)
 const chart=rows.map((r:any)=>({name:r.group,actual_denial_rate:r.actual_denial_rate,predicted_denial_rate:r.predicted_denial_rate}))
 return <Panel title="How the model performed across the data"
   subtitle="Pick a dimension. Groups come from HMDA fields held out of training — they label rows for monitoring and are never model inputs.">
  <State request={dimensions}>
   <div className="segmented" role="group" aria-label="Choose a dimension">
    {(dimensions.data?.dimensions||[]).map((d:any)=>
      <button key={d.value} aria-pressed={d.value===dimension} onClick={()=>setDimension(d.value)}>{d.label}</button>)}
   </div>
  </State>
  <State request={performance}>
   <p className="chart-note">Observed denial rate is what actually happened in the 2025 holdout. Predicted denial rate is how often the model flagged at its operating threshold. Separation (ROC-AUC) is how well the model ranks within that group.</p>
   <Chart data={chart} percent horizontal height={Math.max(230,chart.length*52)} series={[
     {key:'actual_denial_rate',name:'Observed denial rate',color:blue},
     {key:'predicted_denial_rate',name:'Model-flagged rate',color:slate}]}/>
   <div className="table-wrap"><table>
    <thead><tr><th>Group</th><th>Records</th><th>Observed denial rate</th><th>Model-flagged rate</th><th>Separation (ROC-AUC)</th><th>Denial recall</th><th>Calibration ratio</th></tr></thead>
    <tbody>{rows.map((r:any)=><tr key={r.group}>
     <td><strong>{r.group}</strong>{r.small_group&&<span className="badge warning">small sample</span>}</td>
     <td>{num(r.n)}</td><td>{pct(r.actual_denial_rate)}</td><td>{pct(r.predicted_denial_rate)}</td>
     <td>{dec(r.roc_auc)}</td><td>{pct(r.denial_recall)}</td><td>{dec(r.calibration_ratio,2)}</td></tr>)}
    </tbody></table></div>
   {gaps.length>0&&<p className="chart-note">Not shown above: {gaps.map((g:any)=>`${g.group} (${num(g.n)} records)`).join(', ')}. These describe gaps in HMDA reporting rather than groups of people, so a difference against them is a data-quality finding, not a fair-lending one.</p>}
   <p className="chart-note">Calibration ratio near 1.00 means predicted risk matched observed risk for that group. Full fairness measures, including where the model adds disparity, are on the Fairness page.</p>
  </State>
 </Panel>
}

function Headline(){
 const headline=useApi('model/headline')
 const d=headline.data
 return <State request={headline}>
  {d&&<><div className="stats">
   <Stat label="Separation (ROC-AUC)" value={dec(d.champion?.roc_auc)} note={`LightGBM on the ${d.holdout_year} holdout`}/>
   <Stat label="Precision-recall (AUC-PR)" value={dec(d.champion?.auc_pr)} note={`Baseline logistic regression ${dec(d.baseline?.auc_pr)}`}/>
   <Stat label="Operating threshold" value={String(d.champion?.threshold ?? '—')} note="Score at or above this is flagged as denial risk"/>
   <Stat label="Training rows" value={num(d.training_rows?.lightgbm_tuned)} note="2021–2023 applications, every row"/>
  </div>
  <p className="body-copy">{d.headline}</p>
  {d.caveat&&<Notice>{d.caveat}</Notice>}
  <p className="chart-note">{d.target_note}</p></>}
 </State>
}

function ModelDetail(){
 const detail=useApi('model/detail')
 const d=detail.data
 const leaky=Object.entries(d?.excluded_leaky_fields||{})
 const protectedFields=Object.entries(d?.excluded_protected_attributes||{})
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
     <p className="chart-note"><strong>Prohibited bases ({protectedFields.length}):</strong> {protectedFields.map(([k])=>k).join(', ')||'—'} — excluded from training and refused at the scoring endpoint.</p>
     <p className="chart-note"><strong>Leaky fields ({leaky.length}):</strong> fields only knowable after the decision, such as denial reason and rate spread. Including them would inflate accuracy and teach the model nothing.</p></div>
   </div>
   <h3>What moves the score</h3>
   <Chart data={(d.shap||[]).slice(0,10).map((s:any)=>({name:s.feature,mean_abs_shap:s.mean_abs_shap}))}
     horizontal height={380} series={[{key:'mean_abs_shap',name:'Mean |SHAP| (log-odds)',color:blue}]}/>
   <p className="chart-note">Mean absolute SHAP value: how much each input moves the score on average, regardless of direction. Debt-to-income and loan-to-value dominate — the two ratios an underwriter would look at first.</p>
   {d.split&&<><h3>Split</h3><dl>
     <dt>Train</dt><dd>{d.split.train_years?.join(', ')||d.split.train||'2021–2023'}</dd>
     <dt>Validate</dt><dd>{d.split.validation_years?.join(', ')||d.split.validation||'2024'}</dd>
     <dt>Holdout</dt><dd>{d.split.holdout_years?.join(', ')||d.split.holdout||'2025'}</dd>
   </dl><p className="chart-note">Split by year, not at random: the model is tested on applications from a year it never saw, which is how it would be used.</p></>}
   </>}
  </State>
 </Panel>
}

export function Overview(){
 return <><Headline/><Performance/><ModelDetail/></>
}

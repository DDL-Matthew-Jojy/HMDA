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
 // Observed rate vs the model's MEAN PREDICTED RISK. These are the two
 // quantities that should agree. Charting the flagged rate here instead
 // invited the false reading that the model undercounts every group: the
 // flagged rate is a function of the 0.28 threshold, not of accuracy.
 const chart=rows.map((r:any)=>({name:r.group,actual_denial_rate:r.actual_denial_rate,mean_denial_score:r.mean_denial_score}))
 const worst=rows.reduce((a:any,r:any)=>!a||Math.abs((r.calibration_ratio??1)-1)>Math.abs((a.calibration_ratio??1)-1)?r:a,null)
 return <Panel title="How the model performed across the data"
   subtitle="Pick a dimension. Groups come from HMDA fields held out of training — they label rows for monitoring and are never model inputs.">
  <State request={dimensions}>
   <div className="segmented" role="group" aria-label="Choose a dimension">
    {(dimensions.data?.dimensions||[]).map((d:any)=>
      <button key={d.value} aria-pressed={d.value===dimension} onClick={()=>setDimension(d.value)}>{d.label}</button>)}
   </div>
  </State>
  <State request={performance}>
   <p className="chart-note">These two bars should agree. <strong>Observed denial rate</strong> is what actually happened in the 2025 holdout; <strong>average predicted risk</strong> is the mean probability the model assigned to that group. Where they line up, the model has the level roughly right.</p>
   <Chart data={chart} percent horizontal height={Math.max(230,chart.length*52)} series={[
     {key:'actual_denial_rate',name:'Observed denial rate',color:blue},
     {key:'mean_denial_score',name:'Average predicted risk',color:slate}]}/>
   {worst&&<p className="chart-note">Closest agreement is a calibration ratio of 1.00. The widest miss on this dimension is <strong>{worst.group}</strong> at {dec(worst.calibration_ratio,2)} — the model {(worst.calibration_ratio??1)<1?'under-states':'over-states'} risk for that group. A ratio that moves in different directions across groups is a fair-lending finding in its own right, not just a tuning detail.</p>}
   <div className="table-wrap"><table>
    <thead><tr><th>Group</th><th>Records</th><th>Observed denial rate</th><th>Model-flagged rate</th><th>Separation (ROC-AUC)</th><th>Denial recall</th><th>Calibration ratio</th></tr></thead>
    <tbody>{rows.map((r:any)=><tr key={r.group}>
     <td><strong>{r.group}</strong>{r.small_group&&<span className="badge warning">small sample</span>}</td>
     <td>{num(r.n)}</td><td>{pct(r.actual_denial_rate)}</td><td>{pct(r.predicted_denial_rate)}</td>
     <td>{dec(r.roc_auc)}</td><td>{pct(r.denial_recall)}</td><td>{dec(r.calibration_ratio,2)}</td></tr>)}
    </tbody></table></div>
   {gaps.length>0&&<p className="chart-note">Not shown above: {gaps.map((g:any)=>`${g.group} (${num(g.n)} records)`).join(', ')}. These describe gaps in HMDA reporting rather than groups of people, so a difference against them is a data-quality finding, not a fair-lending one.</p>}
   <p className="chart-note"><strong>Model-flagged rate</strong> is how often the score crossed the {''}operating threshold. It sits below the observed rate for every group by construction: with a denial base rate near 9%, only the clearest cases clear the bar. It is a function of where the threshold is set, not a measure of accuracy — compare it with denial recall, not with the observed rate.</p>
   <p className="chart-note">Full fairness measures, including where the model adds disparity, are on the Fairness page.</p>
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
  <p className="body-copy">The tuned LightGBM beats the logistic baseline on every measure. It is a tool for deciding which applications to look at first — not a replacement for underwriting, and not a judgement about any individual.</p>
  <details><summary>Why it can only go so far</summary>
   <p className="chart-note">{d.headline}</p>
   <p className="chart-note">Public HMDA data has no credit score, assets, reserves or employment history — the things an underwriter relies on most. Any model built on this data is bounded by that, which is why it is used for prioritising review rather than deciding outcomes.</p>
   <p className="chart-note">{d.target_note}</p></details>
  {d.caveat&&<Notice>{d.caveat}</Notice>}</>}
 </State>
}

/** AUC answers "how well does it rank?"; a reviewer asks "what do I find if I
 *  can only look at 1% of files?". That is the number worth leading with. */
function Capacity(){
 const capacity=useApi('capacity')
 const d=capacity.data
 const top=(d?.rows||[])[0]
 return <Panel title="What the model is actually useful for"
   subtitle="Capture and precision at realistic review capacities, against random sampling.">
  <State request={capacity}>
   {d&&<>
   <p className="body-copy">Nobody reviews every application. The question that matters is: <strong>if you can only look at some of them, which ones should you look at?</strong> That is what this model is for — it sorts applications by risk so the ones most likely to be denied come first.</p>
   {top&&<p className="body-copy">Review the riskiest <strong>{Math.round(top.capacity*100)}%</strong> — that is {num(top.reviews)} of {num(d.population)} applications — and <strong>{pct(top.queue_precision,0)} of what you open is a real denial</strong>. Pick the same number at random and you would find about {top.lift_vs_random?dec(top.lift_vs_random,0):'—'}× fewer.</p>}
   {top&&<div className="stats">
     <Stat label="If you review this share" value={`${Math.round(top.capacity*100)}%`} note={`${num(top.reviews)} applications`}/>
     <Stat label="…this much is a real denial" value={pct(top.queue_precision,0)} note="Out of everything you open"/>
     <Stat label="…compared with random" value={`${dec(top.lift_vs_random,1)}× better`} note="Real denials found for the same effort"/>
     <Stat label="Denials overall" value={pct(d.prevalence,1)} note={`${num(d.denials)} of ${num(d.population)} applications`}/>
   </div>}
   <div className="table-wrap"><table>
    <thead><tr><th>If you review…</th><th>That many applications</th><th>You catch this share of all denials</th><th>And this much of what you open is a real denial</th><th>Better than random by</th></tr></thead>
    <tbody>{(d.rows||[]).map((r:any)=><tr key={r.capacity}>
     <td><strong>{Math.round(r.capacity*100)}% of applications</strong></td>
     <td>{num(r.reviews)}</td><td>{pct(r.capture_rate,1)}</td>
     <td>{pct(r.queue_precision,1)}</td><td>{dec(r.lift_vs_random,1)}×</td></tr>)}
    </tbody></table></div>
   <p className="chart-note">The trade-off runs down the table: review more and you catch more denials, but a larger share of what you open turns out to be fine. Where to stop is a business decision about reviewer time, not a property of the model.</p>
   <details><summary>How the cut-off was chosen</summary><p className="chart-note">The operating threshold of {d.threshold} was selected on the 2024 validation data by balancing missed denials against wasted reviews equally. If a missed denial costs more than a wasted review, the threshold should move.</p></details>
   </>}
  </State>
 </Panel>
}

export function Overview(){
 return <><Headline/><Capacity/><Performance/></>
}

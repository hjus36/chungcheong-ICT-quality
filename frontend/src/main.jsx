import React, {useEffect, useMemo, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Activity, LayoutDashboard, UploadCloud, ChartNoAxesCombined, History, FlaskConical, ArrowUpRight, ArrowRight, Check, CheckCircle2, AlertTriangle, X, Download, Search, FileSpreadsheet, ChevronRight, ChevronLeft, Database, Layers, RefreshCw, LoaderCircle, Info} from 'lucide-react';
import {ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ReferenceLine, BarChart, Bar, ScatterChart, Scatter} from 'recharts';
import './styles.css';
import './forest.css';
import {Home, ReviewPanel} from './Screens.jsx';
import {InputUnits, NormalizedPreview, LotScope, ModelInputs, compareLot, inLot, UNASSIGNED} from './Traceability.jsx';
import './traceability.css';

const API = import.meta.env.DEV ? '/api' : '';
const LABELS = {part_id:'부품 ID (사이클)', lot_id:'LOT 번호 (생산 묶음)', cycle_start_at:'사이클 시작 시각',cycle_end_at:'사이클 종료 시각',data_source:'자료 출처',material:'재료',actual_label:'실제 판정 (0/1)'};
const label = s => LABELS[s] || s;
const fmt = (v,n=3) => v == null ? '—' : Number(v).toLocaleString('ko-KR',{maximumFractionDigits:n});
const pct = v => `${fmt(v*100,1)}%`;
const cycleStamp = new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Seoul',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'});
function cycleRange(row){
  if(!row.cycle_start_at || !row.cycle_end_at) return '기록 없음';
  const [start, end]=[row.cycle_start_at,row.cycle_end_at].map(v=>new Date(v));
  if(!Number.isFinite(+start) || !Number.isFinite(+end)) return '기록 없음';
  const [a,b]=[start,end].map(v=>cycleStamp.format(v));
  return a+' – '+(a.slice(0,10)===b.slice(0,10)?b.slice(11):b);
}
const date = v => v ? new Date(v).toLocaleString('ko-KR',{timeZone:'Asia/Seoul',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'}) : '이전 버전';
const SYNTH = 'synthetic_im', REAL = 'ProBayes_IM_v2';
const source = s => s === SYNTH ? '합성 기능검증' : s === REAL ? 'ProBayes 실측' : '이전 모델 기록';
const judged = v => v == null ? '제공되지 않음' : v ? '불량 (1)' : '정상 (0)';
async function api(path, options){
  const response = await fetch(API+path, options);
  if (!response.ok){
    let d; try {d=(await response.json()).detail} catch {d='서버 응답을 읽을 수 없습니다.'}
    throw new Error(typeof d==='string'?d:(d?.message || '입력을 확인하세요.')+(d?.missing_columns ? ' '+d.missing_columns.map(label).join(', ') : ''));
  }
  return response.json();
}
const Badge = ({children,tone=''}) => <span className={`badge ${tone}`}>{children}</span>;
function Empty({title,body,action}){return <div className="empty"><Layers size={34}/><h3>{title}</h3><p>{body}</p>{action}</div>}
function Metric({title,value,sub,icon:Icon,tone=''}){return <div className={`metric ${tone}`}><div className="metric-label">{title}<Icon size={18}/></div><strong>{value}</strong><small>{sub}</small></div>}
function Card({title,sub,action,children,className=''}){return <section className={`card ${className}`}><div className="card-head"><div><h3>{title}</h3>{sub&&<p>{sub}</p>}</div>{action}</div>{children}</section>}
function App(){
  const [view,setView]=useState(() => ['dashboard','variables','model','history','upload'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'home'),[schema,setSchema]=useState(null),[model,setModel]=useState(null),[run,setRun]=useState(null);
  const [error,setError]=useState(''),[busy,setBusy]=useState(''),[boot,setBoot]=useState(true);
  const [file,setFile]=useState(null),[preview,setPreview]=useState(null),[mapping,setMapping]=useState({}),[units,setUnits]=useState({}),[validation,setValidation]=useState(null);
  const [history,setHistory]=useState({items:[],total:0}),[historySearch,setHistorySearch]=useState(''),[historySource,setHistorySource]=useState(''),[offset,setOffset]=useState(0);
  const [search,setSearch]=useState(''),[filter,setFilter]=useState('all'),[page,setPage]=useState(0),[detail,setDetail]=useState(null),[feature,setFeature]=useState('');
  const [selected,setSelected]=useState(null);
  const [lot,setLot]=useState('');
  const uploadStep=validation?2:preview?1:0;
  const stepTitles=['데이터 업로드','입력 데이터 확인','검증 결과'];
  useEffect(()=>{const restore=()=>{const v=location.hash.slice(1);setView(['upload','variables','model','history','dashboard'].includes(v)?v:'home');setDetail(null)};window.addEventListener('hashchange',restore);return()=>window.removeEventListener('hashchange',restore)},[]);
  const nav=[['dashboard','분석 대시보드',LayoutDashboard],['upload','데이터 업로드',UploadCloud],['variables','공정변수 분석',ChartNoAxesCombined],['model','모델 검증',FlaskConical],['history','분석 이력',History]];
  const headings={dashboard:['공정의 변화를 읽고, 품질을 살피다.','분석 대시보드'],upload:['공정 데이터를 분석 가능한 형태로 연결합니다.','데이터 업로드'],variables:['변수의 분포와 품질 결과의 관계를 확인합니다.','공정변수 분석'],model:['모델이 잘하는 것과 놓치는 것을 확인합니다.','모델 검증'],history:['저장 당시의 모델과 결과를 다시 확인합니다.','분석 이력']};
  useEffect(()=>{Promise.all([api('/schema'),api('/model'),api('/runs?limit=10')]).then(async([s,m,h])=>{setSchema(s);setModel(m);setHistory(h);setFeature(m.feature_analysis[0]?.feature||'');if(h.items.length){setRun(await api('/runs/'+h.items[0].run_id))}}).catch(e=>setError(e.message)).finally(()=>setBoot(false))},[]);
  useEffect(()=>{const handler=e=>{if(e.key==='Escape')setDetail(null)};window.addEventListener('keydown',handler);return()=>window.removeEventListener('keydown',handler)},[]);
  useEffect(()=>{if(view!=='history')return;let active=true;api(`/runs?limit=10&offset=${offset}&search=${encodeURIComponent(historySearch)}&source=${encodeURIComponent(historySource)}`).then(h=>{if(active)setHistory(h)}).catch(e=>{if(active)setError(e.message)});return()=>{active=false}},[view,offset,historySearch,historySource]);
  function go(v){setView(v);if(location.hash!=='#'+v)window.history.pushState(null,'','#'+v);window.scrollTo(0,0);setError('');setDetail(null)}
  function resetUpload(){setFile(null);setPreview(null);setValidation(null);setUnits({});setMapping({});go('upload')}
  function selectLot(id){
    setLot(id);setSearch('');setFilter('all');setPage(0);setSelected(null);setDetail(null);
  }
  function review(result){setRun(result);selectLot('');go('dashboard')}
  async function showExample(){await task('합성 예제를 분석합니다',async()=>{
    const sample=await fetch(API+'/sample?kind=synthetic');
    if(!sample.ok)throw new Error('합성 예제를 불러올 수 없습니다.');
    const form=new FormData();form.append('file',await sample.blob(),'synthetic_demo.csv');
    review(await api('/predict',{method:'POST',body:form}));
  })}
  async function task(name, fn){setBusy(name);setError('');try{await fn()}catch(e){setError(e.message)}finally{setBusy('')}}
  async function loadPreview(next, preset={}){
    setFile(next);setPreview(null);setValidation(null);setMapping({});setUnits(preset);
    const body=new FormData();
    body.append('file',next);
    const metadata=await api('/preview',{method:'POST',body});
    setPreview(metadata);
    setMapping(Object.fromEntries(Object.entries(metadata.suggested_mapping).map(([k,v])=>[v,k])));
  }
  function chooseFile(next){if(next)return task('파일을 읽고 있습니다',()=>loadPreview(next))}
  async function useSample(kind){
    resetUpload();
    await task('예제 파일을 준비합니다',async()=>{
      const response=await fetch(API+'/sample?kind='+kind);
      if(!response.ok)throw new Error('예제 파일을 불러오지 못했습니다.');
      const filename={real:'probayes_real_demo.csv',test:'test_upload.csv',lot:'lot_demo.csv'}[kind]||'synthetic_demo.csv';
      const sample=new File([await response.blob()],filename,{type:'text/csv'});
      await loadPreview(sample,kind==='lot'?{DXP_HoldingPressure1:'MPa', CALC_InjectionStroke:'cm'}:{});
    });
  }
  function updateUnit(feature, unit){
    setUnits(previous=>({...previous,[feature]:unit}));
    setError('');setValidation(null);
  }
  function updateMapping(field, column){
    setMapping(previous=>({...previous,[field.name]:column}));
    if(field.kind==='feature')updateUnit(field.name,field.unit);
    setError('');setValidation(null);
  }
  function form(){
    const body=new FormData();
    const bySource=Object.fromEntries(Object.entries(mapping).filter(([,v])=>v).map(([k,v])=>[v,k]));
    // Explicitly deselected columns must not be auto-connected again by the API.
    for(const column of Object.keys(preview.suggested_mapping)){
      if(!Object.hasOwn(bySource,column))bySource[column]='';
    }
    const inputUnits=Object.fromEntries(schema.fields
      .filter(f=>f.kind==='feature' && f.input_units && mapping[f.name])
      .map(f=>[f.name,units[f.name] || f.unit]));
    body.append('file',file);
    body.append('mapping',JSON.stringify(bySource));
    body.append('units',JSON.stringify(inputUnits));
    return body;
  }
  const mappedSources=Object.values(mapping).filter(Boolean);
  const duplicateMapping=new Set(mappedSources).size!==mappedSources.length;
  const unmapped=schema?.required_columns.filter(k=>!mapping[k])||[];
  async function validate(){await task('데이터를 검증합니다',async()=>setValidation(await api('/validate',{method:'POST',body:form()})))}
  async function predict(){await task('모델 분석과 이력 저장을 진행합니다',async()=>{review(await api('/predict',{method:'POST',body:form()}));setHistory(await api('/runs?limit=10'))})}
  async function openRun(id){await task('저장 결과를 불러옵니다',async()=>review(await api('/runs/'+id)))}
  const lots=useMemo(()=>{
    const ids=new Set((run?.results||[]).map(r=>r.lot_id || ''));
    const unassigned=ids.delete('');
    if(!ids.size)return [];
    const sorted=[...ids].sort();
    return unassigned?[...sorted,'']:sorted;
  },[run]);
  const rows=useMemo(()=>(run?.results||[]).filter(r=>inLot(r,lot)),[run,lot]);
  const lotErrors=useMemo(()=>(run?.errors||[]).filter(r=>inLot(r,lot)),[run,lot]);
  const comparison=useMemo(()=>lot?compareLot(rows):run?.summary?.label_comparison,[lot,rows,run]);
  const lotLabel=lot===UNASSIGNED?'LOT 미지정':lot;
  const lotQuery=lot?'lot_id='+encodeURIComponent(lot.trim()):'';
  const exportUrl=API+'/runs/'+run?.run_id+'/export';
  const priority=rows.filter(r=>r.review_priority==='우선 검토').length;
  const filtered=useMemo(()=>rows.filter(r=>(filter==='all'||r.review_priority===filter)&&String(r.part_id).includes(search)),[rows,filter,search]);
  const trend=useMemo(()=>[...rows].sort((a,b)=>(a.cycle_start_at||a.part_id).localeCompare(b.cycle_start_at||b.part_id)).map(r=>({id:r.part_id,score:r.risk_score})),[rows]);
  const distribution=[0,.2,.4,.6,.8].map((v,i)=>({name:`${v.toFixed(1)}–${(v+.2).toFixed(1)}`,count:rows.filter(r=>r.risk_score>=v&&(i===4?r.risk_score<=1:r.risk_score<v+.2)).length}));
  const analysis=model?.feature_analysis.find(f=>f.feature===feature);
  const realSampleAvailable=schema?.sample_availability?.real===true;
  const currentUnit=analysis?.unit||schema?.fields.find(f=>f.name===feature)?.unit||'';
  const currentRows=filtered.slice(page*10,page*10+10);
  const selectedRow=currentRows.find(r=>r.part_id===selected)||currentRows[0];
  return <div className={'app-shell forest '+view}>
    <header className="forest-nav"><button className="wordmark" aria-label="무한루프 홈" disabled={!!busy} onClick={()=>go('home')}><b aria-hidden="true">∞</b> 무한루프</button>
      <nav aria-label="주요 메뉴">{nav.map(([id,text])=><button key={id} disabled={!!busy} aria-current={view===id?'page':undefined} onClick={()=>id==='upload'?resetUpload():go(id)}>{text}</button>)}</nav><small>충청권 ICT 현장적용</small></header>
    <div className="main-shell"><main>
      {schema?.public_demo&&<aside className="demo-notice" aria-label="공개 체험 안내"><strong>공개 체험용</strong><span>합성 예제로 시작하세요. 업로드한 분석 결과와 파일명은 모든 방문자에게 공개됩니다. 이력은 최근 {schema.history_limit}건만 보관하며 서버 재시작 시 삭제될 수 있습니다. 개인정보·기업 비공개 자료는 올리지 마세요.</span></aside>}
      {view!=='home'&&<div className="page-head"><div><small>사출성형 품질위험　/　{headings[view][1]}</small><h1>{view==='upload'?stepTitles[uploadStep]:view==='dashboard'?'부품 검토':headings[view][1]}</h1><p>{view==='dashboard'&&run?<>{run.filename}　·　{source(run.data_scope)}　·　{date(run.created_at)}</>:view==='upload'&&file?file.name:headings[view][0]}</p></div>{view==='dashboard'&&<button className="primary" disabled={!!busy} onClick={resetUpload}>＋ 새 데이터 분석</button>}</div>}
      {error&&<div className="error-box" role="alert"><AlertTriangle size={20}/><div><b>확인이 필요합니다</b><p>{error}</p></div><button className="icon-button" aria-label="오류 닫기" onClick={()=>setError('')}><X size={17}/></button></div>}
      {busy&&<div className="progress" role="status"><LoaderCircle className="spin" size={18}/>{busy}</div>}
      {boot?<Empty title="분석 환경을 불러오고 있습니다" body="데이터 스키마와 모델 정보를 확인합니다."/>:<>
      {view==='home'&&<Home go={v=>v==='upload'?resetUpload():go(v)} example={showExample} busy={!!busy}/>}
      {view==='dashboard'&&<>
        {!run?<Card title="첫 분석을 시작해 보세요" sub="사이클(부품) 단위 CSV·Excel 파일을 업로드하거나 준비된 예제로 시작합니다."><Empty title="공정 데이터가 품질 판단의 근거가 됩니다" body="업로드 → 항목 연결 → 데이터 검증 → 품질위험 분석" action={<div className="button-row"><button className="primary" onClick={()=>useSample(realSampleAvailable?'real':'synthetic')}>{realSampleAvailable?'실측 예제로 시작':'합성 예제로 시작'}<ArrowRight size={17}/></button><button onClick={()=>useSample('synthetic')}>합성 예제로 기능 확인</button></div>}/></Card>:<>
          <div className="notice"><Info size={18}/><span>위험 점수는 보정된 추정 확률로, 검토 우선순위 참고용입니다. 실제 불량 여부는 품질검사로 확인해야 합니다.</span><button onClick={()=>go('model')}>검증 결과<ArrowUpRight size={15}/></button></div>
          <LotScope lots={lots} selected={lot} onSelect={selectLot} total={rows.length} priority={priority}/>
          <div className="review-grid"><div>
          <Card title="부품 검토 목록" sub={run.filename||'이전 버전 기록'} action={
            <a className="button" href={exportUrl+(lotQuery?'?'+lotQuery:'')}
              title={lot?'선택한 LOT의 모든 부품을 내려받습니다.':'파일 전체 분석 결과를 내려받습니다.'}>
              <Download size={16}/>{lot?'LOT 결과 CSV':lots.length?'전체 결과 CSV':'결과 CSV'}
            </a>
          }>
            <div className="table-tools"><div className="segmented">{[['all','전체'],['우선 검토','우선 검토'],['통상 검토','통상 검토']].map(([k,t])=><button className={filter===k?'selected':''} key={k} onClick={()=>{setFilter(k);setPage(0)}}>{t}</button>)}</div><label className="search"><Search size={16}/><input aria-label="부품 ID 검색" placeholder="부품 ID 검색" value={search} onChange={e=>{setSearch(e.target.value);setPage(0)}}/></label></div>
            <div className="table-scroll"><table><thead><tr><th scope="col">{lots.length?'부품 ID / LOT':'부품 ID'}</th><th scope="col">사이클 시작</th><th scope="col">위험 점수 (0~1)</th><th scope="col">검토 구분</th><th scope="col">통계 구간 이탈</th><th/></tr></thead><tbody>{currentRows.map(r=><tr key={r.part_id} className={selectedRow?.part_id===r.part_id?'picked':''} onClick={()=>setSelected(r.part_id)}><td><button className="text-button lot" onClick={()=>setSelected(r.part_id)}>{r.part_id}</button>{lots.length>0&&<small className="part-lot">{r.lot_id||'LOT 미지정'}</small>}</td><td>{date(r.cycle_start_at)}</td><td><div className="score-cell"><span>{fmt(r.risk_score)}</span><div className="mini-track"><i style={{width:pct(r.risk_score),background:r.review_priority==='우선 검토'?'#b36d45':'#7a9c83'}}/></div></div></td><td><Badge tone={r.review_priority==='우선 검토'?'amber':'teal'}>{r.review_priority}</Badge></td><td>{r.outside_training_reference.length}개 변수</td><td><button aria-label={`${r.part_id} 상세`} className="icon-button" onClick={()=>setDetail(r)}><ArrowUpRight size={17}/></button></td></tr>)}</tbody></table></div>{!filtered.length&&<Empty title="조건에 맞는 부품이 없습니다" body="검색어나 검토 구분을 변경해 주세요."/>}<div className="pagination"><span>{filtered.length}건 · 위험 점수 높은 순</span><div><button aria-label="이전 부품 페이지" disabled={!page} onClick={()=>setPage(page-1)}><ChevronLeft size={16}/></button><span>{page+1} / {Math.max(1,Math.ceil(filtered.length/10))}</span><button aria-label="다음 부품 페이지" disabled={(page+1)*10>=filtered.length} onClick={()=>setPage(page+1)}><ChevronRight size={16}/></button></div></div>
          </Card></div><ReviewPanel row={selectedRow} hasLots={lots.length>0} fmt={fmt} cycleRange={cycleRange} label={label} onDetail={setDetail}/></div>
          {comparison&&<LabelComparison c={comparison} lotLabel={lotLabel} synthetic={run.data_scope===SYNTH}/>}
          <details className="extra"><summary>부품별 추이와 분석 요약 보기</summary>          <div className="metrics"><Metric title="분석한 부품" value={<>{rows.length}<em>건</em></>} sub={lot?lotLabel:`전체 ${run.input_rows}행 중 오류 ${run.error_rows}행 제외`} icon={Layers}/><Metric title="우선 검토 부품" value={<>{priority}<em>건</em></>} sub={`검토 경계 ${fmt(run.alert_threshold,3)} 이상`} icon={AlertTriangle} tone="amber"/><Metric title="평균 위험 점수" value={fmt(rows.reduce((s,r)=>s+r.risk_score,0)/Math.max(rows.length,1))} sub="0~1 모델 점수 · 불량률과 다름" icon={Activity}/><Metric title="통계 구간 이탈 부품" value={<>{rows.filter(r=>r.outside_training_reference.length).length}<em>건</em></>} sub="학습 5~95% 구간 기준 · 규격 아님" icon={ChartNoAxesCombined}/></div>
          <div className="chart-grid"><Card title="부품별 품질위험 점수" sub="공정 시작 시각 순 · 실시간 센서 추이가 아닙니다" action={<Badge>경계 {fmt(run.alert_threshold,3)}</Badge>}><div className="chart"><ResponsiveContainer><LineChart data={trend} margin={{top:12,right:18,left:-20,bottom:4}}><CartesianGrid strokeDasharray="3 5" vertical={false}/><XAxis dataKey="id" tick={{fontSize:10}} minTickGap={35}/><YAxis domain={[0,1]} tick={{fontSize:11}}/><Tooltip formatter={v=>[fmt(v),'위험 점수']} labelFormatter={v=>'부품 '+v}/><ReferenceLine y={run.alert_threshold} stroke="#cb8a2d" strokeDasharray="5 5"/><Line type="linear" dataKey="score" stroke="#138579" strokeWidth={2.5} dot={{r:3}} activeDot={{r:5}} isAnimationActive={false}/></LineChart></ResponsiveContainer></div></Card><Card title="위험 점수 분포" sub={lot?lotLabel:'선택한 분석의 부품 수'}><div className="chart"><ResponsiveContainer><BarChart data={distribution} margin={{top:12,right:10,left:-25,bottom:4}}><CartesianGrid strokeDasharray="3 5" vertical={false}/><XAxis dataKey="name" tick={{fontSize:10}}/><YAxis allowDecimals={false} tick={{fontSize:11}}/><Tooltip formatter={v=>[v+'건','부품 수']}/><Bar dataKey="count" fill="#7bada5" radius={[5,5,0,0]} maxBarSize={40} isAnimationActive={false}/></BarChart></ResponsiveContainer></div></Card></div>
          </details>
          {lotErrors.length>0&&<Card title={`분석에서 제외한 ${lotErrors.length}행`} sub={lotLabel}
            action={<a className="button" href={exportUrl+'?kind=errors'+(lotQuery?'&'+lotQuery:'')}><Download size={16}/>{lot?'LOT 오류 CSV':'오류 CSV'}</a>}>
            <ErrorTable errors={lotErrors}/>
          </Card>}
          <div className="record-footer"><Database size={15}/><span>저장 완료 · {run.model_version} · {run.run_id}</span></div>
        </>}
      </>}
      {view==='upload'&&schema&&<>
        <div className="step-rail">{['파일 선택','항목 연결','검증 결과'].map((s,i)=><button key={s} aria-current={i===uploadStep?'step':undefined} disabled={!!busy||i>=uploadStep} onClick={i===0?resetUpload:()=>setValidation(null)}>{i+1}　{s}</button>)}</div>
        {uploadStep===0&&<div className="upload-grid">
          <Card title="부품 파일" sub={`CSV(UTF-8·CP949) 또는 Excel(xlsx) · 최대 10MB / ${schema.max_rows.toLocaleString('ko-KR')}행`}>
            <label className={`dropzone ${busy?'disabled':''}`} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(!busy)chooseFile(e.dataTransfer.files[0])}}>
              <input type="file" aria-label="데이터 파일 선택" accept=".csv,.xlsx" disabled={!!busy} onChange={e=>chooseFile(e.target.files[0])}/>
              <div className="upload-icon"><UploadCloud size={27}/></div>
              <strong>{file?file.name:'파일을 끌어 놓거나 클릭해 선택하세요'}</strong>
              <span>공정 완료 후 사이클 단위로 집계한 자료를 사용합니다.</span>
            </label>
            <div className="sample-links">
              <span>예제로 시작하기</span>
              {schema.sample_availability?.lot&&<button className="lot-example" disabled={!!busy} onClick={()=>useSample('lot')}>
                <Layers size={15}/>LOT·단위 변환 예제
              </button>}
              <button disabled={!!busy} onClick={()=>useSample('synthetic')}>합성 예제 불러오기</button>
              <button disabled={!!busy} onClick={()=>useSample('test')}>오류 포함 예제</button>
              <button disabled={!!busy||!realSampleAvailable} title={realSampleAvailable?'':'실측 예제는 별도 확보가 필요합니다'} onClick={()=>useSample('real')}><FileSpreadsheet size={15}/>실측 예제 불러오기</button>
            </div>
          </Card>
          <Card title="파일 준비" className="guide-card">
            <p><CheckCircle2 size={18}/>한 행은 부품 한 개입니다. LOT 번호를 연결하면 생산 묶음별로 검토할 수 있습니다.</p>
            <p><CheckCircle2 size={18}/>직접 올린 파일은 다음 단계에서 원본 단위를 선택하세요. 기본값은 보압 bar, 사출 거리 mm입니다.</p>
            <p><CheckCircle2 size={18}/>실측과 합성 자료는 서로 다른 파일로 준비하세요.</p>
            <p><CheckCircle2 size={18}/>사이클 중 측정값만 입력합니다. 검사·사후측정({schema.excluded_input_prefixes?.join(' ')}) 열은 특징으로 연결할 수 없습니다.</p>
            <p><Info size={18}/>실제 판정(actual_label)은 예측 후 비교에만 씁니다.</p>
            <div className="example-downloads">
              {schema.sample_availability?.lot&&<a href={API+'/sample?kind=lot'}>LOT 합성 예제 (MPa, cm)<Download size={15}/></a>}
              <a href={API+'/sample?kind=synthetic'}>표준 입력 예제 다운로드<Download size={15}/></a>
              <a href={API+'/sample?kind=test'}>오류 행 포함 검증 예제<Download size={15}/></a>
            </div>
          </Card>
        </div>}
        {preview&&!validation&&<><Card title="파일 미리보기" sub={`처음 ${preview.sample.length}행 · 전체 ${preview.rows}행`}><div className="table-scroll preview-table"><table><thead><tr>{preview.columns.map(c=><th scope="col" key={c}>{c}</th>)}</tr></thead><tbody>{preview.sample.map((r,i)=><tr key={i}>{preview.columns.map(c=><td key={c}>{String(r[c]??'—')}</td>)}</tr>)}</tbody></table></div></Card>
        <Card title="공통항목 연결" sub="같은 이름의 열은 자동 연결합니다. 연결할 열을 바꾸면 해당 항목의 원본 단위가 기본값으로 돌아갑니다." action={<Badge tone={unmapped.length?'amber':'teal'}>{schema.required_columns.length-unmapped.length}/{schema.required_columns.length} 필수 연결</Badge>}>
          <InputUnits fields={schema.fields} units={units} mapping={mapping} busy={!!busy} onChange={updateUnit}/>
          <div className="mapping-table table-scroll">
            <table><thead><tr><th scope="col">공통항목</th><th scope="col">원본 파일의 열</th><th scope="col">기준 단위 · 허용 범위</th><th scope="col">용도</th></tr></thead>
              <tbody>{schema.fields.map(f=><tr key={f.name}>
                <td>{label(f.name)}{f.required&&<span className="required"> *</span>}</td>
                <td><select aria-label={f.name+' 연결'} disabled={!!busy} value={mapping[f.name]||''} onChange={e=>updateMapping(f,e.target.value)}>
                  <option value="">{f.required?'연결 필요':'사용하지 않음'}</option>
                  {preview.columns.map(c=><option key={c} value={c}>{c}</option>)}
                </select></td>
                <td>{f.kind==='feature'?<span title={f.description}>{f.unit} · {fmt(f.min)}~{fmt(f.max)}{!f.required&&<small> · 비면 대체</small>}</span>:'—'}</td>
                <td><Badge tone={f.kind==='quality'?'amber':f.name==='lot_id'?'teal':''}>{f.kind==='feature'?'모델 입력':f.kind==='quality'?'사후 비교 전용':f.name==='lot_id'?'LOT별 조회':'부품 정보'}</Badge></td>
              </tr>)}</tbody>
            </table>
          </div>
          <div className="card-actions"><span>{duplicateMapping?'같은 원본 열을 여러 항목에 연결할 수 없습니다.':unmapped.length?`필수 ${unmapped.length}개 항목을 연결해 주세요.`:'선택한 단위를 기준 단위로 변환한 뒤 허용 범위를 검사합니다.'}</span><button className="primary" disabled={!!busy||!!unmapped.length||duplicateMapping} onClick={validate}><Check size={17}/>데이터 검증</button></div>
        </Card></>}
        {validation&&<Card title="입력 데이터 검사" sub="오류행은 제외합니다. 필수 특징이 비면 제외하고, 선택 특징 결측은 학습 중앙값으로 대체합니다."><div className="validation-stats"><div><strong>{validation.valid_rows}</strong>분석 가능 행</div><div><strong>{validation.error_rows}</strong>제외할 행</div><div><strong>{validation.missing_cells}</strong>대체할 결측값</div><div><strong>{validation.imputed_rows}</strong>결측 대체 행</div></div><NormalizedPreview validation={validation}/>{validation.ignored_columns.length>0&&<p className="muted">추론에서 제외하는 추가 열: {validation.ignored_columns.join(', ')}</p>}{validation.error_rows>0&&<ErrorTable errors={validation.errors}/>}<div className="card-actions"><Badge tone={validation.data_scope===SYNTH?'amber':'teal'}>{source(validation.data_scope)}</Badge><button className="primary" disabled={!!busy||!validation.valid_rows} onClick={predict}>{validation.valid_rows}행 분석 및 저장<ArrowRight size={17}/></button></div></Card>}
      </>}
      {view==='variables'&&model&&<>

        <Card title="선택 변수" sub={`모델 입력 ${model.feature_count}개와 Filter 상위 특징 · 정상 부품 기준 참고 구간`}><select className="feature-select" aria-label="분석 변수" value={feature} onChange={e=>setFeature(e.target.value)}>{model.feature_analysis.map(f=><option key={f.feature} value={f.feature}>{f.in_model?'★ ':''}{label(f.feature)}{f.in_model?' (모델 입력)':''}</option>)}</select>{analysis&&<div className="reference-values"><span>단위 <b>{currentUnit}</b></span><span>5백분위 <b>{fmt(analysis.q05)}</b></span><span>중앙값 <b>{fmt(analysis.median)}</b></span><span>95백분위 <b>{fmt(analysis.q95)}</b></span><span>불량과 Spearman 상관 <b>{fmt(analysis.spearman)}</b></span><span>결측 <b>{pct(analysis.missing_rate)}</b></span></div>}{analysis?.description&&<p className="muted">{analysis.description}</p>}</Card>
        {analysis&&<div className="chart-grid equal"><Card title="학습(dev) 부품의 변수 분포" sub={`${label(feature)} (${currentUnit})`}><div className="chart tall"><ResponsiveContainer><BarChart data={analysis.histogram.map(h=>({...h,range:`${fmt(h.low,1)}~${fmt(h.high,1)}`}))} margin={{top:15,right:15,left:-20,bottom:10}}><CartesianGrid strokeDasharray="3 5" vertical={false}/><XAxis dataKey="range" tick={{fontSize:9}} angle={-15} height={45}/><YAxis allowDecimals={false}/><Tooltip formatter={v=>[v+'건','부품 수']}/><Bar dataKey="count" fill="#588e68" radius={[4,4,0,0]} isAnimationActive={false}/></BarChart></ResponsiveContainer></div></Card><Card title="변수 구간별 불량 비율" sub="X: 구간 평균값 · Y: 구간 안 불량 비율(%) · 값 순서로 5부품 이상씩 묶은 집계값"><div className="chart tall"><ResponsiveContainer><ScatterChart margin={{top:15,right:20,left:0,bottom:10}}><CartesianGrid strokeDasharray="3 5"/><XAxis type="number" dataKey="value" name={label(feature)} unit={currentUnit} tick={{fontSize:10}} domain={['auto','auto']}/><YAxis type="number" dataKey="defect_rate_percent" name="불량 비율" unit="%" tick={{fontSize:10}}/><Tooltip formatter={(v,n)=>[fmt(v,4),n]}/><Scatter data={analysis.quality_relation} fill="#588e68" fillOpacity={.65} isAnimationActive={false}/></ScatterChart></ResponsiveContainer></div></Card></div>}
        <Card title="모델 입력 변수의 영향" sub="holdout에서 변수를 섞었을 때 PR-AUC가 줄어든 정도(permutation importance)입니다."><div className="importance-list">{model.feature_analysis.filter(f=>f.in_model).sort((a,b)=>b.permutation_ap_drop-a.permutation_ap_drop).slice(0,10).map((f,i)=><button key={f.feature} onClick={()=>setFeature(f.feature)}><span className="rank">{i+1}</span><span className="importance-name">{label(f.feature)}</span><div className="importance-track"><i style={{width:`${Math.max(1,Math.min(100,Math.abs(f.permutation_ap_drop)*400))}%`}}/></div><b>{fmt(f.permutation_ap_drop,4)}</b><small>±{fmt(f.permutation_ap_std,4)} · {f.direction}</small></button>)}</div><p className="footnote">holdout {model.test.count}부품에서 계산한 개발 참고 값입니다. 영향변수를 공정 원인이나 조정 지시로 해석하지 마세요.</p></Card>
      </>}
      {view==='model'&&model&&<>
        <div className="model-hero"><div><Badge tone="outline">현재 선택 모델</Badge><h2>{model.selected_model}</h2><p>{model.version} · 특징 {model.feature_count}개 · 학습(dev) {model.split.dev_rows}부품</p></div><div><small>우선 검토 기준</small><strong>{fmt(model.alert_threshold,3)}</strong></div></div>
        <ModelEvidence model={model}/>
        <Card title="데이터와 판단 기준"><div className="info-grid"><div><h4>사이클 단위 라벨</h4><p>사출 사이클 하나가 한 행입니다. {model.label?.definition}. dev {model.split.dev_rows}부품 · holdout {model.split.holdout_rows}부품.</p></div><div><h4>실험 그룹 분할</h4><p>같은 실험일·실험번호의 부품은 학습과 평가에 나뉘어 들어가지 않습니다. CV도 같은 그룹 단위로 나눕니다.</p></div><div><h4>사이클 중 측정값만 사용</h4><p>예측 시점은 사이클 종료 직후입니다. 탈형 후 IR·카메라, 냉각 후 무게, 시뮬레이션 값은 입력에서 제외했습니다.</p></div><div><h4>보정된 위험 점수</h4><p>점수는 확률로 보정했고, 우선 검토 기준 {fmt(model.alert_threshold,3)}은 CV 예측에서 Recall {fmt(model.risk_bands?.defect_recall,2)}을 맞춘 값입니다.</p></div></div><a className="source-link" href={model.source_url} target="_blank" rel="noreferrer">출처: {model.source?.title||'ProBayes 사출성형 데이터'} · {model.source?.license||'CC BY 4.0'}<ArrowUpRight size={15}/></a></Card>
      </>}
      {view==='history'&&<Card title="저장된 분석" sub="입력 파일 자체는 저장하지 않으며, 결과·입력 해시·모델 버전을 보관합니다." action={<Badge>{history.total}회 분석</Badge>}><div className="table-tools"><label className="search"><Search size={16}/><input aria-label="이력 검색" placeholder="파일명 또는 분석 ID 검색" value={historySearch} onChange={e=>{setHistorySearch(e.target.value);setOffset(0)}}/></label><select aria-label="이력 자료 출처" value={historySource} onChange={e=>{setHistorySource(e.target.value);setOffset(0)}}><option value="">모든 자료</option><option value={REAL}>ProBayes 실측</option><option value={SYNTH}>합성 기능검증</option></select></div>{history.items.length?<><div className="table-scroll"><table><thead><tr><th scope="col">분석 시각 (한국)</th><th scope="col">파일명</th><th scope="col">자료 구분</th><th scope="col">분석 부품</th><th scope="col">모델 버전</th><th/></tr></thead><tbody>{history.items.map(r=><tr key={r.run_id}><td>{date(r.created_at)}</td><td><button className="text-button" disabled={!!busy} onClick={()=>openRun(r.run_id)}>{r.filename||'이전 버전 기록'}</button><small className="id-text">{r.run_id.slice(0,8)}</small></td><td><Badge tone={r.data_scope===SYNTH?'amber':'teal'}>{source(r.data_scope)}</Badge></td><td>{r.predicted_rows}건</td><td><small>{r.model_version}</small></td><td><button disabled={!!busy} onClick={()=>openRun(r.run_id)}>결과 보기<ArrowUpRight size={15}/></button></td></tr>)}</tbody></table></div><div className="pagination"><span>{history.total}개 기록</span><div><button disabled={!offset} aria-label="이전 이력 페이지" onClick={()=>setOffset(Math.max(0,offset-10))}><ChevronLeft size={16}/></button><span>{Math.floor(offset/10)+1}</span><button disabled={offset+10>=history.total} aria-label="다음 이력 페이지" onClick={()=>setOffset(offset+10)}><ChevronRight size={16}/></button></div></div></>:<Empty title="저장된 분석이 없습니다" body="데이터를 분석하면 여기에 기록됩니다."/>}</Card>}
      </>}
      <footer><span>무한루프 · 충청권 ICT 현장적용 프로젝트</span><span>품질검사와 공정 담당자의 판단을 지원합니다.</span></footer>
    </main></div>
    {detail&&<div className="modal-backdrop" onClick={()=>setDetail(null)}>
      <section className="detail-panel" role="dialog" aria-modal="true" aria-label="부품 상세 분석" onClick={e=>e.stopPropagation()}>
        <div className="detail-head">
          <div><span className="eyebrow">부품 상세 분석</span><h2>{detail.part_id||detail.batch_id}</h2></div>
          <button autoFocus className="icon-button" aria-label="상세 닫기" onClick={()=>setDetail(null)}><X/></button>
        </div>
        <Badge tone={detail.review_priority==='우선 검토'?'amber':'teal'}>{detail.review_priority}</Badge>
        <div className="detail-score"><strong>{fmt(detail.risk_score)}</strong><span>모델 위험 점수 (0~1)<br/>실제 불량률과 다릅니다</span></div>
        <dl>
          {lots.length>0&&<><dt>LOT 번호</dt><dd>{detail.lot_id||'미지정'}</dd></>}
          <dt>사이클 시간</dt><dd>{cycleRange(detail)}</dd>
          <dt>재료</dt><dd>{detail.material||'—'}</dd>
          <dt>{run.data_scope===SYNTH?'가상 판정':'실제 판정'}</dt><dd>{judged(detail.actual_label)}</dd>
          <dt>결측 대체</dt><dd>{detail.imputed_columns?.length?detail.imputed_columns.map(label).join(', '):'없음'}</dd>
        </dl>
        <ModelInputs row={detail} run={run} schema={schema}/>
        <h3>통계 참고 구간 이탈 · {detail.outside_training_reference?.length||0}개</h3>
        <p className="muted">학습 정상 부품 5~95백분위입니다. 공정 규격 위반을 뜻하지 않습니다.</p>
        {detail.outside_training_reference?.length
          ? <div className="deviations">{detail.outside_training_reference.map(d=><div key={d.feature}>
            <div><b>{label(d.feature)}</b><Badge tone="amber">{d.direction||'이탈'}</Badge></div>
            <strong>{fmt(d.value)} <small>{d.unit||schema?.fields.find(f=>f.name===d.feature)?.unit}</small></strong>
            <span>참고 구간 {fmt(d.train_q05)} ~ {fmt(d.train_q95)}</span>
          </div>)}</div>
          : <p>통계 구간을 벗어난 변수가 없습니다. 품질 정상 판정을 뜻하지 않습니다.</p>}
      </section>
    </div>}
  </div>;
}
function LabelComparison({c,synthetic,lotLabel}){return <Card title={synthetic?'가상 판정과 비교':'실제 판정과 비교'} sub={`${lotLabel?lotLabel+' · ':''}판정이 있는 부품 ${c.count}개 · 판정은 예측 후 비교에만 사용합니다${synthetic?' · 합성 자료의 라벨은 가상값':''}`}><div className="metrics"><Metric title="불량 탐지" value={c.positive_count?<>{c.tp}<em>/{c.positive_count}</em></>:'—'} sub={c.positive_count?`재현율 ${pct(c.recall)}`:'비교할 불량 부품 없음'} icon={Search}/><Metric title="우선 검토 중 불량" value={c.precision==null?'—':pct(c.precision)} sub={`우선 검토 ${c.tp+c.fp}건 중 ${c.tp}건`} icon={CheckCircle2}/><Metric title="불량 누락 · FN" value={<>{c.fn}<em>건</em></>} sub="불량인데 통상 검토" icon={AlertTriangle} tone="amber"/><Metric title="추가 검토 · FP" value={<>{c.fp}<em>건</em></>} sub="정상인데 우선 검토" icon={Info} tone="amber"/></div></Card>}
function ModelEvidence({model}){
  const t=model.test, sel=model.selected_model, lodo=(model.leave_one_out||[]).filter(r=>r.model_name===sel);
  const yes=v=><Badge tone={v?'teal':'amber'}>{v?'통과':'탈락'}</Badge>;
  return <>
    <div className="notice warning"><AlertTriangle size={20}/><span>현장 성능은 입증되지 않았습니다. holdout 결과는 규칙을 조정하며 이미 확인한 <b>개발 참고 평가</b>이며, 새 독립 검증이 아닙니다.</span></div>
    <Card title="모델 선택 기록표" sub={model.selection_rule}><div className="table-scroll"><table><thead><tr>{['모델','특징 수','CV PR-AUC','판정 기준','Recall','Precision','F2','실험일 제외 최소 Recall','Gate 1','Gate 2','결과'].map(h=><th scope="col" key={h}>{h}</th>)}</tr></thead><tbody>{model.validation_comparison.map(m=><tr key={m.model} className={m.selected?'highlight':''}><td><b>{m.model}</b>{m.selected&&<Badge tone="teal">선택</Badge>}</td><td>{m.features}</td><td>{fmt(m.average_precision)} <small>±{fmt(m.average_precision_std,2)}</small></td><td>{fmt(m.alert_threshold,3)}</td><td>{fmt(m.recall)}</td><td>{fmt(m.precision)}</td><td>{fmt(m.f2)}</td><td>{fmt(m.lodo_recall_min,2)}</td><td>{yes(m.gate1_pass)}</td><td>{yes(m.gate2_pass)}</td><td><small>{m.result}</small></td></tr>)}</tbody></table></div><p className="footnote">{model.selection_reason}. 지표는 dev 안 반복 그룹 CV 예측 기준이며, holdout으로 모델을 다시 고르지 않았습니다.</p></Card>
    <div className="chart-grid equal"><Card title="holdout 혼동행렬" sub={`${t.count}부품 · 개발 참고 평가 · 기준 ${fmt(t.alert_threshold,3)} 고정`}><table><thead><tr><th>실제 / 예측</th><th>통상 검토</th><th>우선 검토</th></tr></thead><tbody><tr><th>실제 정상</th><td>{t.tn} TN</td><td>{t.fp} FP</td></tr><tr><th>실제 불량</th><td>{t.fn} FN</td><td>{t.tp} TP</td></tr></tbody></table><p className="footnote">Recall {pct(t.recall)} · Precision {pct(t.precision)} · F2 {fmt(t.f2)} · PR-AUC {fmt(t.average_precision)} · 우선 검토 비율 {pct(t.alert_rate)}</p></Card>
    <Card title="단순 기준선과 함께 보기" sub="같은 holdout · 높은 Recall만으로 성공을 판단하지 않습니다."><table><thead><tr><th scope="col">방법</th><th scope="col">PR-AUC</th><th scope="col">F2</th><th scope="col">정밀도</th><th scope="col">우선 검토 수</th></tr></thead><tbody>{[{name:sel+' (선택)',...t},...(model.baselines||[])].map(m=><tr key={m.name}><td>{m.name}</td><td>{fmt(m.average_precision)}</td><td>{fmt(m.f2)}</td><td>{m.precision==null?'—':pct(m.precision)}</td><td>{m.tp+m.fp}</td></tr>)}</tbody></table><p className="footnote">설정값(SET_*)만 쓴 모델은 실험 계획을 아는 경우의 참고선입니다. 선택 모델이 전부 우선 검토보다 {t.f2>model.test_all_risk.f2?'F2가 높지만':'F2가 높지 않으며'}, 개발 참고 평가이므로 현장 성능의 근거는 아닙니다.</p></Card></div>
    {lodo.length>0&&<Card title="실험일 제외 진단 (Gate 2)" sub={`실험일 하나를 빼고 나머지로 학습한 뒤 빠진 날을 예측 · CV 판정 기준 그대로 적용`}><div className="table-scroll"><table><thead><tr>{['제외한 실험일','부품','불량','PR-AUC','Recall','Precision'].map(h=><th scope="col" key={h}>{h}</th>)}</tr></thead><tbody>{lodo.map(r=><tr key={r.held_out}><td>{r.held_out}</td><td>{r.n_test}</td><td>{r.n_nok_test}</td><td>{fmt(r.average_precision)}</td><td>{fmt(r.Recall_at_cv_threshold,2)}</td><td>{fmt(r.Precision_at_cv_threshold,2)}</td></tr>)}</tbody></table></div><p className="footnote">한 날이라도 Recall이 기준 미만이면 Gate 2에서 탈락합니다. 처음 보는 날의 공정 조건에도 불량을 잡는지 확인하는 절차입니다.</p></Card>}
  </>
}
function ErrorTable({errors}){
  const showLot=errors.some(row=>row.lot_id);
  return <div className="table-scroll error-table">
    <table>
      <thead><tr><th scope="col">원본 행</th><th scope="col">부품 ID</th>{showLot&&<th scope="col">LOT 번호</th>}<th scope="col">제외 이유</th></tr></thead>
      <tbody>{errors.slice(0,100).map((e,i)=><tr key={i}>
        <td>{e.row}</td><td>{e.part_id||e.batch_id||'—'}</td>{showLot&&<td>{e.lot_id||'—'}</td>}<td>{e.reasons.join(' / ')}</td>
      </tr>)}</tbody>
    </table>
    {errors.length>100&&<p>화면에는 처음 100행을 표시합니다. 전체 오류는 분석 후 CSV에서 확인하세요.</p>}
  </div>;
}

createRoot(document.getElementById('root')).render(<App/>);

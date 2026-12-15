import React from 'react';
import {ArrowRight, Layers, Ruler} from 'lucide-react';

const names = {DXP_HoldingPressure1:'보압', CALC_InjectionStroke:'사출 거리'};
const number = new Intl.NumberFormat('ko-KR', {maximumSignificantDigits: 12});
const measurement = (value, unit) => value == null ? '—' : `${number.format(value)} ${unit || ''}`;
const lotName = value => value || 'LOT 미지정';

// LOT numbers are opaque strings. In particular, 001 and 1 refer to different lots.
// The API trims whitespace, so this option can represent rows missing a LOT.
export const UNASSIGNED = ' ';
export const inLot = (row, selected) => !selected || (row.lot_id || '') === selected.trim();

export function LotScope({lots, selected, onSelect, total, priority}) {
  if (!lots.length) return null;
  const count = lots.length - Number(lots.includes(''));
  return <section className="lot-scope" aria-label="LOT별 검토">
    <label>
      <span><Layers size={16} aria-hidden="true"/>생산 LOT</span>
      <select aria-label="LOT 선택" value={selected} onChange={e => onSelect(e.target.value)}>
        <option value="">전체 LOT ({count}개)</option>
        {lots.map(id => <option key={id} value={id || UNASSIGNED}>{lotName(id)}</option>)}
      </select>
    </label>
    <div className="lot-counts" aria-live="polite">
      <span>분석 부품 <b>{total.toLocaleString('ko-KR')}개</b></span>
      <span>우선 검토 <b>{priority.toLocaleString('ko-KR')}개</b></span>
      <span>통상 검토 <b>{(total-priority).toLocaleString('ko-KR')}개</b></span>
    </div>
  </section>;
}

// Recompute just the post-prediction comparison when a LOT is selected.
// Search and priority filters only narrow the list, never the LOT totals.
export function compareLot(rows) {
  const labeled = rows.filter(r => r.actual_label != null);
  if (!labeled.length) return null;
  const positive_count = labeled.filter(r => r.actual_label === 1).length;
  const flagged = labeled.filter(r => r.review_priority === '우선 검토');
  const tp = flagged.filter(r => r.actual_label === 1).length;
  return {count:labeled.length, positive_count, tp, fn:positive_count-tp, fp:flagged.length-tp,
    recall:positive_count ? tp/positive_count : null, precision:flagged.length ? tp/flagged.length : null};
}

export function InputUnits({fields, units, mapping, busy, onChange}) {
  const features = fields.filter(f => f.kind === 'feature' && f.input_units);
  if (!features.length) return null;
  return <section className="input-units" aria-label="원본 단위 설정">
    <h4><Ruler size={17} aria-hidden="true"/>원본 단위</h4>
    <p>파일의 각 열에서 사용하는 단위를 선택하세요. 한 열에는 한 가지 단위만 사용합니다.</p>
    <div className="unit-grid">
      {features.map(f => {
        const from = units[f.name] || f.unit;
        return <div key={f.name} className="unit-field">
          <label>
            <span>{names[f.name] || f.name}</span>
            <select aria-label={f.name+' 원본 단위'} value={from}
              disabled={busy || !mapping[f.name]} onChange={e => onChange(f.name, e.target.value)}>
              {Object.keys(f.input_units).map(u => <option key={u} value={u}>{u}</option>)}
            </select>
          </label>
          <small>{!mapping[f.name] ? '연결한 열 없음' : from === f.unit ? '그대로 사용' :
            `1 ${from} = ${measurement(f.input_units[from], f.unit)}`}</small>
        </div>;
      })}
    </div>
  </section>;
}

export function NormalizedPreview({validation}) {
  const {input_units, units, preview, lot_count, preview_part_ids} = validation;
  if (!preview?.length || !input_units) return null;
  return <section className="normalized-preview">
    <div className="normalized-heading">
      <h4>모델 입력값 미리보기</h4>
      {!!lot_count && <span>분석 대상 LOT {lot_count}개</span>}
    </div>
    <p>분석 가능한 첫 {preview.length}행을 기준 단위로 표시합니다. 빈 값은 분석 시 대체합니다.</p>
    <div className="table-scroll">
      <table>
        <thead><tr>
          <th scope="col">항목</th>
          <th scope="col">원본 → 기준</th>
          {preview.map((_, i) => <th key={i} scope="col">{preview_part_ids?.[i] || `${i+1}번째`}</th>)}
        </tr></thead>
        <tbody>{Object.entries(units).map(([feature, unit]) =>
          <tr key={feature}>
            <td>{names[feature] || feature}</td>
            <td><span className="unit-path">{input_units[feature]} <ArrowRight size={13} aria-hidden="true"/> <b>{unit}</b></span></td>
            {preview.map((r, i) => <td key={i}>{r[feature] == null ? '빈 값' : number.format(r[feature])}</td>)}
          </tr>
        )}</tbody>
      </table>
    </div>
  </section>;
}

export function ModelInputs({row, run, schema}) {
  if (!row.features) return <p className="muted">이전 버전 기록에는 전체 입력값이 저장되어 있지 않습니다.</p>;
  return <section className="model-inputs">
    <h3>공정 입력값</h3>
    <div className="table-scroll">
      <table>
        <thead><tr><th scope="col">항목</th><th scope="col">원본</th><th scope="col">모델 입력</th></tr></thead>
        <tbody>{Object.entries(row.features).map(([feature, value]) => {
          const unit = run.units?.[feature] || schema?.fields.find(f => f.name === feature)?.unit;
          const imputed = row.imputed_columns?.includes(feature);
          return <tr key={feature}>
            <td title={feature}>{names[feature] || feature}</td>
            <td>{imputed ? '빈 값' : measurement(row.original_numeric_features?.[feature], run.input_units?.[feature] || unit)}</td>
            <td>{imputed ? '학습 중앙값 대체' : measurement(value, unit)}</td>
          </tr>;
        })}</tbody>
      </table>
    </div>
  </section>;
}

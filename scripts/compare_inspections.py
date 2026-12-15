"""Compare saved review priorities to a separate inspection CSV, offline."""
import argparse
import csv
import json
from pathlib import Path


def read_rows(path, *, inspection):
    title = '검사표' if inspection else '예측 결과'
    lot, part, value = ('lot_id', 'part_id', 'actual_label') if inspection else ('LOT_ID', '부품_ID', '검토구분')
    labels = {'1': True, '0': False} if inspection else {'우선 검토': True, '통상 검토': False}
    indexed = {}
    synthetic = False
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not {lot, part, value}.issubset(header):
            raise ValueError(f'{title}의 필수 열이나 중복 열 이름을 확인하세요. 필수 열은 {lot}, {part}, {value}입니다.')
        for row in reader:
            location = f'{title} {reader.line_num}행'
            if None in row or None in row.values():
                raise ValueError(f'{location}의 열 개수가 다릅니다.')
            key = row[lot], row[part]
            if not all(field.strip() for field in key):
                raise ValueError(f'{location}의 LOT 또는 부품 ID가 비었습니다.')
            if key in indexed:
                raise ValueError(f'{location}의 LOT와 부품 ID 조합이 중복됩니다.')
            if row[value] not in labels:
                raise ValueError(f'{location}의 {value} 값은 {" 또는 ".join(labels)}만 허용합니다.')
            indexed[key] = labels[row[value]]
            synthetic |= row.get('자료출처') == 'synthetic_im'
    if not indexed:
        raise ValueError(f'{title}에 데이터 행이 없습니다.')
    return indexed, synthetic


def compare(results_path, inspections_path):
    results, synthetic_results = read_rows(results_path, inspection=False)
    inspections, synthetic_inspections = read_rows(inspections_path, inspection=True)
    common = results.keys() & inspections.keys()
    matched = len(common)
    status = 'all_keys_matched' if len(results) == len(inspections) == matched else 'partial'
    report = {
        'status': status if matched else 'no_matches',
        'scope': '공통 키만 집계합니다. 키 일치만으로 독립 검증이나 현장 성능을 입증할 수 없습니다.',
        'synthetic_source_detected': synthetic_results or synthetic_inspections,
        'results': len(results), 'inspections': len(inspections), 'matched': matched,
        'results_only': len(results) - matched, 'inspections_only': len(inspections) - matched,
        'tp': None, 'fn': None, 'fp': None, 'tn': None, 'recall': None, 'precision': None,
    }
    if not matched:
        return report
    tp = sum(results[k] and inspections[k] for k in common)
    fn = sum(not results[k] and inspections[k] for k in common)
    fp = sum(results[k] and not inspections[k] for k in common)
    report.update(tp=tp, fn=fn, fp=fp, tn=matched-tp-fn-fp,
                  recall=tp/(tp+fn) if tp+fn else None,
                  precision=tp/(tp+fp) if tp+fp else None)
    return report


def main():
    parser = argparse.ArgumentParser(description='LOT와 부품 ID로 예측 결과와 별도 검사표를 대조합니다.')
    parser.add_argument('results', help='웹에서 내려받은 결과 CSV')
    parser.add_argument('inspections', help='별도 검사표 CSV (lot_id, part_id, actual_label)')
    args = parser.parse_args()
    try:
        report = compare(args.results, args.inspections)
    except (OSError, UnicodeError, csv.Error):
        parser.error('파일 경로와 UTF-8 CSV 형식을 확인하세요.')
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

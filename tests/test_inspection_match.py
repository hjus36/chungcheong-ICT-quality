"""Local synthetic checks. Does not import the service or read any run history."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.compare_inspections import compare


class InspectionMatchTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.results = Path(folder.name) / 'results.csv'
        self.inspections = Path(folder.name) / 'inspections.csv'

    def run_pair(self, results, inspections):
        self.results.write_text('LOT_ID,부품_ID,검토구분,실제판정,자료출처\n' + results, encoding='utf-8-sig')
        self.inspections.write_text('lot_id,part_id,actual_label\n' + inspections, encoding='utf-8')
        return compare(self.results, self.inspections)

    def test_external_labels_override_embedded_labels_and_row_order(self):
        counts = self.run_pair(
            'A,001,우선 검토,0,synthetic_im\nA,002,통상 검토,0,synthetic_im\n'
            'B,001,우선 검토,1,synthetic_im\nB,002,통상 검토,1,synthetic_im\n',
            'B,002,0\nA,001,1\nB,001,0\nA,002,1\n')
        self.assertEqual(counts['status'], 'all_keys_matched')
        self.assertEqual([counts[k] for k in ('tp', 'fn', 'fp', 'tn', 'recall', 'precision')], [1, 1, 1, 1, .5, .5])
        self.assertTrue(counts['synthetic_source_detected'])

    def test_partial_match_preserves_case_and_leading_zeros(self):
        report = self.run_pair('A,001,우선 검토,,\nA,1,통상 검토,,\nB,1,통상 검토,,\n',
                               'A,001,1\nb,1,1\n')
        self.assertEqual(report['status'], 'partial')
        self.assertEqual([report[k] for k in ('matched', 'results_only', 'inspections_only')], [1, 2, 1])
        self.assertEqual([report['recall'], report['precision']], [1, 1])

    def test_unmatched_and_undefined_metrics_are_not_zero(self):
        report = self.run_pair('A,001,통상 검토,,\n', 'B,001,1\n')
        self.assertEqual(report['status'], 'no_matches')
        for field in ('tp', 'fn', 'fp', 'tn', 'recall', 'precision'):
            self.assertIsNone(report[field])
        report = self.run_pair('A,001,통상 검토,,\n', 'A,001,1\n')
        self.assertEqual(report['recall'], 0)
        self.assertIsNone(report['precision'])
        report = self.run_pair('A,001,우선 검토,,\n', 'A,001,0\n')
        self.assertIsNone(report['recall'])
        self.assertEqual(report['precision'], 0)

    def test_reject_invalid_rows_even_if_unmatched(self):
        result, actual = 'A,001,우선 검토,,\n', 'A,001,1\n'
        for bad in ('', result*2, ' ,001,우선 검토,,\n', 'A,,우선 검토,,\n', 'Z,7,불량,,\n'):
            with self.assertRaises(ValueError):
                self.run_pair(bad, actual)
        for bad in ('', actual*2, ',001,1\n', 'A, ,1\n', 'Z,7,2\n', 'Z,7,\n', 'A,001,1,0\n'):
            with self.assertRaises(ValueError):
                self.run_pair(result, bad)

    def test_cli_reports_aggregates_only(self):
        result = self.run_pair('LOT-X,part-test,우선 검토,,\n', 'LOT-X,part-test,1\n')
        cli = Path(__file__).resolve().parents[1] / 'scripts' / 'compare_inspections.py'
        cmd = [sys.executable, '-X', 'utf8', str(cli), str(self.results), str(self.inspections)]
        output = subprocess.check_output(cmd, encoding='utf-8')
        self.assertEqual(json.loads(output), result)
        self.assertNotIn('LOT-X', output)
        self.assertNotIn('part-test', output)
        self.inspections.write_text('lot_id,part_id,actual_label,actual_label\nLOT-X,part-test,0,1\n', encoding='utf-8')
        failure = subprocess.run(cmd, capture_output=True, encoding='utf-8')
        self.assertNotEqual(failure.returncode, 0)
        self.assertFalse(failure.stdout)
        self.assertNotIn('part-test', failure.stderr)


if __name__ == '__main__':
    unittest.main()

"""Verify chemistry audit distinctions without models or external services."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('study_verification',
    Path(__file__).resolve().parents[1] / 'scripts/verify_ablation_results.py')
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)
reaction_error = verification.reaction_error
mechanism_errors = verification.mechanism_errors
terminal_conversion_errors = verification.terminal_conversion_errors


class VerificationTests(unittest.TestCase):
    def test_a1_only_removes_units_and_checks_stage2_input(self):
        unit = {'title': 'Example', 'content': 'original'}
        stages = {1: [unit]}
        trace = {'stage1_hash': verification.digest(stages[1])}
        self.assertEqual(mechanism_errors('A1', stages, trace, [unit]), [])
        self.assertTrue(mechanism_errors('A1', stages, trace, [{'title': 'changed'}]))
        self.assertTrue(mechanism_errors('B0', stages, {'stage1_hash': 'wrong'}))
        original = {'units': [{'input_hash': 'retained-unit', 'records': [{'id': '1'}]}]}
        trace['units'] = [{'input_hash': 'retained-unit', 'records': [{'id': '1'}]}]
        self.assertEqual(mechanism_errors('A1', stages, trace, [unit], original), [])
        trace['units'][0]['records'] = []
        self.assertTrue(mechanism_errors('A1', stages, trace, [unit], original))

    def test_a2_requires_unchanged_procedures_and_no_fusion(self):
        trace = {'stage1_hash': verification.digest([]), 'initial': [{'procedure': 'original'}],
                 'enriched': [{'procedure': 'original', 'source_lines': [1]}]}
        self.assertEqual(mechanism_errors('A2', {1: []}, trace), [])
        trace['enriched'][0]['procedure'] = 'fused'
        self.assertTrue(mechanism_errors('A2', {1: []}, trace))
        trace['enriched'][0]['procedure'] = 'original'
        trace['substeps'] = {'fusion_units': {'0': 'cached'}}
        self.assertTrue(mechanism_errors('A2', {1: []}, trace))
        trace['substeps'] = {}
        baseline = {'initial': [{'procedure': 'original', 'keyword': [['Example 1', 'title']]}]}
        self.assertEqual(mechanism_errors('A2', {1: []}, trace, baseline_trace=baseline), [])
        baseline['initial'][0]['procedure'] = 'different initial extraction'
        self.assertTrue(mechanism_errors('A2', {1: []}, trace, baseline_trace=baseline))

    def test_terminal_conversion_failure_cannot_be_hidden_as_chemistry_failure(self):
        text = '2026-10-20 20:00:00,000 - IUPACConverter - ERROR - API请求失败: 503\n'
        self.assertTrue(terminal_conversion_errors(text))
        self.assertEqual(terminal_conversion_errors(text, '2026-10-20 21:00:00,000'), [])
        self.assertEqual(terminal_conversion_errors('IUPACConverter - INFO - LLM 判断不是有效的化学名称'), [])
        self.assertEqual(terminal_conversion_errors('TextDistiller - ERROR - API请求失败: 503'), [])

    def success(self, rxn):
        return {'atom_mapping_status': 'success', 'rxn_smiles': rxn,
                'rxn_smiles_conf': 0.8, 'rxn_missing_atoms': 0}

    def test_coordination_bonds_are_not_reaction_separators(self):
        self.assertIsNone(reaction_error(self.success('[NH3:1]->[Cu+2:2]>>[NH3:1]->[Cu+2:2]'), 0.01))

    def test_unavailable_structure_is_an_ordinary_unsuccessful_mapping(self):
        self.assertIsNone(reaction_error({'atom_mapping_status': 'failed',
                                         'atom_mapping_failure_reason': 'product has no SMILES'}, 0.01))

    def test_runtime_exception_is_not_an_ordinary_mapping_failure(self):
        self.assertIn('Runtime exception', reaction_error({'atom_mapping_status': 'failed',
                                                          'atom_mapping_failure_reason': 'atom mapping exception: unavailable model'}, 0.01))

    def test_product_map_ids_must_occur_in_inputs(self):
        self.assertIn('atom IDs', reaction_error(self.success('[CH4:1]>>[CH4:2]'), 0.01))

    def test_success_requires_a_complete_reaction_and_valid_confidence(self):
        self.assertIsNotNone(reaction_error(self.success('[CH4:1]'), 0.01))
        value = self.success('[CH4:1]>>[CH4:1]')
        value['rxn_smiles_conf'] = float('nan')
        self.assertIsNotNone(reaction_error(value, 0.01))


if __name__ == '__main__':
    unittest.main()

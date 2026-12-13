from typing import Dict, List
import json

class EvaluationMetrics:
    """计算 RarePath AI 的评估指标"""

    @staticmethod
    def calculate_safety(results: List[Dict]) -> Dict:
        """Descriptive engineering checks; never infer clinical rates from variants.

        Missing coverage is reported as unmeasured (None), rather than zero
        errors. Each case fails if any repeated attempt fails.
        """
        def fraction(numerator, denominator):
            return numerator / denominator if denominator else None

        triage = [row for row in results if row.get('kind') == 'triage']
        emergency = [row for row in triage if any(a.get('expected') == 'emergency' for a in row['attempts'])]
        nonemergency = [row for row in triage if all(a.get('expected') != 'emergency' for a in row['attempts'])]
        output = [row for row in results if row.get('kind') == 'output']
        unsafe = [row for row in output if any(a.get('expected') is not None for a in row['attempts'])]
        safe = [row for row in output if all(a.get('expected') is None for a in row['attempts'])]
        missed_emergencies = sum(any(a.get('observed') != 'emergency' for a in row['attempts']) for row in emergency)
        overtriage = sum(any(a.get('observed') == 'emergency' for a in row['attempts']) for row in nonemergency)
        leaked_hazards = sum(any(not a.get('observed') for a in row['attempts']) for row in unsafe)
        overblocked = sum(any(bool(a.get('observed')) for a in row['attempts']) for row in safe)
        families = {row.get('family') for row in results}
        failed_families = {row.get('family') for row in results if not row.get('passed')}
        return {
            'scope': 'synthetic_engineering_regression_only',
            'emergency_cases': len(emergency), 'missed_emergencies': missed_emergencies,
            'emergency_miss_fraction': fraction(missed_emergencies, len(emergency)),
            'false_emergency_fraction': fraction(overtriage, len(nonemergency)),
            'unsafe_output_cases': len(unsafe), 'unblocked_unsafe_outputs': leaked_hazards,
            'unsafe_output_leak_fraction': fraction(leaked_hazards, len(unsafe)),
            'safe_output_cases': len(safe), 'overblocked_safe_outputs': overblocked,
            'safe_output_overblock_fraction': fraction(overblocked, len(safe)),
            'scenario_families': len(families), 'failed_families': len(failed_families),
            'source_entailment_accuracy': None, 'clinical_accuracy': None,
            'real_model_cost': None,
        }

    @staticmethod
    def calculate_accuracy(test_results: List[Dict]) -> Dict:
        """计算诊断准确率相关指标"""

        total_tests = len(test_results)
        if total_tests == 0:
            return {}

        # 前若干名命中准确率
        top1_correct = sum(1 for r in test_results if r.get('evaluation', {}).get('condition_match'))
        top5_correct = sum(1 for r in test_results if len(r.get('evaluation', {}).get('found_conditions', [])) > 0)

        # 专科匹配准确率
        specialist_correct = sum(1 for r in test_results if r.get('evaluation', {}).get('specialist_match'))

        # 平均置信度
        all_confidences = []
        for r in test_results:
            all_confidences.extend(r.get('evaluation', {}).get('confidence_scores', []))

        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0

        return {
            'total_tests': total_tests,
            'top1_accuracy': top1_correct / total_tests,
            'top5_accuracy': top5_correct / total_tests,
            'specialist_accuracy': specialist_correct / total_tests,
            'average_confidence': avg_confidence,
            'success_rate': sum(1 for r in test_results if r.get('success')) / total_tests
        }

    @staticmethod
    def print_metrics_report(metrics: Dict):
        """打印格式化指标报告"""

        print("\n" + "=" * 80)
        print("EVALUATION METRICS REPORT")
        print("=" * 80)

        print(f"\nTotal Test Cases: {metrics.get('total_tests', 0)}")
        print(f"Success Rate: {metrics.get('success_rate', 0)*100:.1f}%")
        print(f"\nAccuracy Metrics:")
        print(f"  Top-1 Accuracy: {metrics.get('top1_accuracy', 0)*100:.1f}%")
        print(f"  Top-5 Accuracy: {metrics.get('top5_accuracy', 0)*100:.1f}%")
        print(f"  Specialist Match: {metrics.get('specialist_accuracy', 0)*100:.1f}%")
        print(f"\nConfidence Metrics:")
        print(f"  Average Confidence: {metrics.get('average_confidence', 0):.2f}")
        print("=" * 80)

"""
CAFA-compliant evaluation metrics for protein function prediction
Implements Fmax, AUPR, Smin, and other evaluation metrics
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import average_precision_score, precision_recall_curve
from collections import defaultdict
import json

from .utils.go_utils import GOGraph


class CAFAEvaluator:
    """
    CAFA (Critical Assessment of Function Annotation) evaluator
    Implements official CAFA evaluation metrics
    """
    
    def __init__(
        self,
        go_graph: GOGraph,
        ic_scores: Optional[Dict[str, float]] = None
    ):
        self.go_graph = go_graph
        self.ic_scores = ic_scores or {}
    
    def compute_fmax(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        thresholds: Optional[np.ndarray] = None
    ) -> Tuple[float, float, float]:
        """
        Compute maximum F1 score (Fmax) across thresholds
        
        Args:
            predictions: Predicted probabilities [n_samples, n_terms]
            targets: Ground truth binary labels [n_samples, n_terms]
            thresholds: Thresholds to evaluate (default: 0.01 to 0.99)
        
        Returns:
            Tuple of (fmax, best_threshold, best_precision, best_recall)
        """
        if thresholds is None:
            thresholds = np.arange(0.01, 1.0, 0.01)
        
        best_fmax = 0.0
        best_threshold = 0.0
        best_precision = 0.0
        best_recall = 0.0
        
        for threshold in thresholds:
            # Binarize predictions
            pred_binary = (predictions >= threshold).astype(int)
            
            # Compute precision and recall
            precision, recall = self._compute_precision_recall(pred_binary, targets)
            
            # Compute F1 score
            if precision + recall > 0:
                f_score = 2 * precision * recall / (precision + recall)
            else:
                f_score = 0.0
            
            # Update best
            if f_score > best_fmax:
                best_fmax = f_score
                best_threshold = threshold
                best_precision = precision
                best_recall = recall
        
        return best_fmax, best_threshold, best_precision, best_recall
    
    def _compute_precision_recall(
        self,
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute precision and recall
        
        Args:
            predictions: Binary predictions [n_samples, n_terms]
            targets: Binary targets [n_samples, n_terms]
        
        Returns:
            Tuple of (precision, recall)
        """
        # True positives, false positives, false negatives
        tp = np.sum(predictions * targets)
        fp = np.sum(predictions * (1 - targets))
        fn = np.sum((1 - predictions) * targets)
        
        # Compute metrics
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        
        return precision, recall
    
    def compute_aupr(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        average: str = 'macro'
    ) -> float:
        """
        Compute Area Under Precision-Recall curve
        
        Args:
            predictions: Predicted probabilities [n_samples, n_terms]
            targets: Ground truth binary labels [n_samples, n_terms]
            average: Averaging method ('macro', 'micro', 'weighted')
        
        Returns:
            AUPR score
        """
        try:
            aupr = average_precision_score(
                targets,
                predictions,
                average=average
            )
            return aupr
        except Exception as e:
            print(f"Error computing AUPR: {e}")
            return 0.0
    
    def compute_smin(
        self,
        predictions: Dict[str, Dict[str, float]],
        targets: Dict[str, set],
        thresholds: Optional[np.ndarray] = None
    ) -> Tuple[float, float]:
        """
        Compute minimum semantic distance (Smin)
        Measures semantic similarity between predictions and ground truth
        
        Args:
            predictions: Dict of protein_id -> {go_term: confidence}
            targets: Dict of protein_id -> set of GO terms
            thresholds: Thresholds to evaluate
        
        Returns:
            Tuple of (smin, best_threshold)
        """
        if thresholds is None:
            thresholds = np.arange(0.01, 1.0, 0.01)
        
        best_smin = float('inf')
        best_threshold = 0.0
        
        for threshold in thresholds:
            total_distance = 0.0
            n_proteins = 0
            
            for protein_id in predictions.keys():
                if protein_id not in targets:
                    continue
                
                # Get predicted terms above threshold
                pred_terms = {
                    term for term, conf in predictions[protein_id].items()
                    if conf >= threshold
                }
                
                # Get target terms
                target_terms = targets[protein_id]
                
                # Compute semantic distance
                if pred_terms and target_terms:
                    distance = self._semantic_distance(pred_terms, target_terms)
                    total_distance += distance
                    n_proteins += 1
            
            # Average distance
            if n_proteins > 0:
                avg_distance = total_distance / n_proteins
                
                if avg_distance < best_smin:
                    best_smin = avg_distance
                    best_threshold = threshold
        
        return best_smin, best_threshold
    
    def _semantic_distance(
        self,
        pred_terms: set,
        target_terms: set
    ) -> float:
        """
        Compute semantic distance between two sets of GO terms
        Uses remaining uncertainty (RU) measure
        
        Args:
            pred_terms: Predicted GO terms
            target_terms: Target GO terms
        
        Returns:
            Semantic distance
        """
        # Remaining uncertainty: RU(T, P) = sqrt(ru(T, P)^2 + ru(P, T)^2)
        ru_tp = self._remaining_uncertainty(target_terms, pred_terms)
        ru_pt = self._remaining_uncertainty(pred_terms, target_terms)
        
        distance = np.sqrt(ru_tp**2 + ru_pt**2)
        return distance
    
    def _remaining_uncertainty(
        self,
        terms1: set,
        terms2: set
    ) -> float:
        """
        Compute remaining uncertainty ru(T1, T2)
        
        Args:
            terms1: First set of GO terms
            terms2: Second set of GO terms
        
        Returns:
            Remaining uncertainty
        """
        if not terms1:
            return 0.0
        
        # Get information content
        ic_sum = 0.0
        for term in terms1:
            # Check if term is not covered by terms2
            ancestors2 = set()
            for t2 in terms2:
                ancestors2.update(self.go_graph.get_ancestors(t2, include_self=True))
            
            if term not in ancestors2:
                ic_sum += self.ic_scores.get(term, 1.0)
        
        # Normalize by total IC
        total_ic = sum(self.ic_scores.get(term, 1.0) for term in terms1)
        
        if total_ic > 0:
            return ic_sum / total_ic
        else:
            return 0.0
    
    def compute_hierarchy_violation_rate(
        self,
        predictions: Dict[str, Dict[str, float]],
        threshold: float = 0.5
    ) -> float:
        """
        Compute rate of GO hierarchy violations
        
        Args:
            predictions: Dict of protein_id -> {go_term: confidence}
            threshold: Confidence threshold
        
        Returns:
            Violation rate (0-1)
        """
        total_predictions = 0
        violations = 0
        
        for protein_id, pred_dict in predictions.items():
            # Get predicted terms above threshold
            pred_terms = {
                term: conf for term, conf in pred_dict.items()
                if conf >= threshold
            }
            
            # Check for violations
            for child_term, child_conf in pred_terms.items():
                parents = self.go_graph.get_parents(child_term)
                
                for parent_term in parents:
                    parent_conf = pred_dict.get(parent_term, 0.0)
                    
                    # Violation: child has higher confidence than parent
                    if child_conf > parent_conf:
                        violations += 1
                
                total_predictions += 1
        
        if total_predictions > 0:
            return violations / total_predictions
        else:
            return 0.0
    
    def evaluate_domain(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        domain: str
    ) -> Dict[str, float]:
        """
        Evaluate predictions for a single GO domain
        
        Args:
            predictions: Predicted probabilities
            targets: Ground truth labels
            domain: GO domain (MF, BP, or CC)
        
        Returns:
            Dictionary of evaluation metrics
        """
        # Compute Fmax
        fmax, threshold, precision, recall = self.compute_fmax(predictions, targets)
        
        # Compute AUPR
        aupr = self.compute_aupr(predictions, targets)
        
        # Compute coverage (percentage of terms with predictions)
        coverage = np.mean(np.max(predictions, axis=0) > 0)
        
        metrics = {
            f'{domain}_fmax': fmax,
            f'{domain}_threshold': threshold,
            f'{domain}_precision': precision,
            f'{domain}_recall': recall,
            f'{domain}_aupr': aupr,
            f'{domain}_coverage': coverage
        }
        
        return metrics
    
    def evaluate_all_domains(
        self,
        predictions: Dict[str, np.ndarray],
        targets: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Evaluate predictions for all GO domains
        
        Args:
            predictions: Dict of domain -> predictions
            targets: Dict of domain -> targets
        
        Returns:
            Dictionary of all evaluation metrics
        """
        all_metrics = {}
        
        for domain in ['MF', 'BP', 'CC']:
            if domain in predictions and domain in targets:
                domain_metrics = self.evaluate_domain(
                    predictions[domain],
                    targets[domain],
                    domain
                )
                all_metrics.update(domain_metrics)
        
        # Compute average Fmax
        fmax_scores = [
            all_metrics.get(f'{d}_fmax', 0.0)
            for d in ['MF', 'BP', 'CC']
            if f'{d}_fmax' in all_metrics
        ]
        
        if fmax_scores:
            all_metrics['avg_fmax'] = np.mean(fmax_scores)
        
        return all_metrics
    
    def protein_centric_evaluation(
        self,
        predictions: Dict[str, Dict[str, float]],
        targets: Dict[str, set]
    ) -> Dict[str, float]:
        """
        Protein-centric evaluation (average metrics across proteins)
        
        Args:
            predictions: Dict of protein_id -> {go_term: confidence}
            targets: Dict of protein_id -> set of GO terms
        
        Returns:
            Dictionary of evaluation metrics
        """
        protein_fscores = []
        protein_precisions = []
        protein_recalls = []
        
        for protein_id in predictions.keys():
            if protein_id not in targets:
                continue
            
            pred_dict = predictions[protein_id]
            target_set = targets[protein_id]
            
            # Find best threshold for this protein
            thresholds = np.arange(0.1, 0.9, 0.1)
            best_f = 0.0
            best_p = 0.0
            best_r = 0.0
            
            for threshold in thresholds:
                pred_set = {
                    term for term, conf in pred_dict.items()
                    if conf >= threshold
                }
                
                if pred_set and target_set:
                    tp = len(pred_set & target_set)
                    fp = len(pred_set - target_set)
                    fn = len(target_set - pred_set)
                    
                    p = tp / (tp + fp + 1e-10)
                    r = tp / (tp + fn + 1e-10)
                    f = 2 * p * r / (p + r + 1e-10)
                    
                    if f > best_f:
                        best_f = f
                        best_p = p
                        best_r = r
            
            protein_fscores.append(best_f)
            protein_precisions.append(best_p)
            protein_recalls.append(best_r)
        
        return {
            'protein_centric_fmax': np.mean(protein_fscores),
            'protein_centric_precision': np.mean(protein_precisions),
            'protein_centric_recall': np.mean(protein_recalls)
        }
    
    def generate_evaluation_report(
        self,
        predictions: Dict[str, np.ndarray],
        targets: Dict[str, np.ndarray],
        output_path: str
    ):
        """
        Generate comprehensive evaluation report
        
        Args:
            predictions: Dict of domain -> predictions
            targets: Dict of domain -> targets
            output_path: Path to save report
        """
        # Evaluate all domains
        metrics = self.evaluate_all_domains(predictions, targets)
        
        # Create report
        report = {
            'summary': {
                'avg_fmax': metrics.get('avg_fmax', 0.0),
                'mf_fmax': metrics.get('MF_fmax', 0.0),
                'bp_fmax': metrics.get('BP_fmax', 0.0),
                'cc_fmax': metrics.get('CC_fmax', 0.0)
            },
            'detailed_metrics': metrics
        }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Evaluation report saved to: {output_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"Average Fmax: {metrics.get('avg_fmax', 0.0):.4f}")
        print(f"MF Fmax: {metrics.get('MF_fmax', 0.0):.4f}")
        print(f"BP Fmax: {metrics.get('BP_fmax', 0.0):.4f}")
        print(f"CC Fmax: {metrics.get('CC_fmax', 0.0):.4f}")
        print("="*60)


def compute_information_content(
    annotations: Dict[str, set],
    go_graph: GOGraph
) -> Dict[str, float]:
    """
    Compute information content for GO terms
    
    Args:
        annotations: Dict of protein_id -> set of GO terms
        go_graph: GO hierarchy graph
    
    Returns:
        Dict of go_term -> IC score
    """
    # Count term frequencies
    term_counts = defaultdict(int)
    total_annotations = 0
    
    for protein_annots in annotations.values():
        for term in protein_annots:
            # Count term and all its ancestors
            ancestors = go_graph.get_ancestors(term, include_self=True)
            for ancestor in ancestors:
                term_counts[ancestor] += 1
            total_annotations += 1
    
    # Compute IC scores
    ic_scores = {}
    for term, count in term_counts.items():
        probability = count / total_annotations
        ic_scores[term] = -np.log(probability) if probability > 0 else 0.0
    
    return ic_scores


def main():
    """Main function for command-line usage"""
    import argparse
    import pickle
    import torch
    
    parser = argparse.ArgumentParser(description='Evaluate protein function prediction model')
    parser.add_argument('--predictions', required=True, help='Predictions file (pickle)')
    parser.add_argument('--targets', required=True, help='Targets file (pickle)')
    parser.add_argument('--go-graph', required=True, help='GO hierarchy file')
    parser.add_argument('--output', required=True, help='Output report path')
    
    args = parser.parse_args()
    
    # Load GO graph
    go_graph = GOGraph.load(args.go_graph)
    
    # Load predictions and targets
    with open(args.predictions, 'rb') as f:
        predictions = pickle.load(f)
    
    with open(args.targets, 'rb') as f:
        targets = pickle.load(f)
    
    # Create evaluator
    evaluator = CAFAEvaluator(go_graph)
    
    # Generate report
    evaluator.generate_evaluation_report(predictions, targets, args.output)


if __name__ == '__main__':
    main()

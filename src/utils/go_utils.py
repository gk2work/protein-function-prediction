"""Gene Ontology utility functions"""

import json
import networkx as nx
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict
from pathlib import Path


class GOGraph:
    """Gene Ontology hierarchy graph"""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self.term_names = {}
        self.term_namespaces = {}
        self.obsolete_terms = set()
    
    def add_term(
        self, 
        go_id: str, 
        name: str = "", 
        namespace: str = "", 
        is_obsolete: bool = False
    ):
        """Add a GO term to the graph"""
        self.graph.add_node(go_id)
        self.term_names[go_id] = name
        self.term_namespaces[go_id] = namespace
        
        if is_obsolete:
            self.obsolete_terms.add(go_id)
    
    def add_relationship(self, child: str, parent: str, relation_type: str = "is_a"):
        """Add parent-child relationship"""
        self.graph.add_edge(child, parent, relation=relation_type)
    
    def get_ancestors(self, go_id: str, include_self: bool = True) -> Set[str]:
        """Get all ancestor terms (parents, grandparents, etc.)"""
        if go_id not in self.graph:
            return set()
        
        ancestors = set(nx.ancestors(self.graph, go_id))
        
        if include_self:
            ancestors.add(go_id)
        
        return ancestors
    
    def get_descendants(self, go_id: str, include_self: bool = True) -> Set[str]:
        """Get all descendant terms (children, grandchildren, etc.)"""
        if go_id not in self.graph:
            return set()
        
        descendants = set(nx.descendants(self.graph, go_id))
        
        if include_self:
            descendants.add(go_id)
        
        return descendants
    
    def get_parents(self, go_id: str) -> Set[str]:
        """Get immediate parent terms"""
        if go_id not in self.graph:
            return set()
        
        return set(self.graph.successors(go_id))
    
    def get_children(self, go_id: str) -> Set[str]:
        """Get immediate child terms"""
        if go_id not in self.graph:
            return set()
        
        return set(self.graph.predecessors(go_id))
    
    def get_namespace(self, go_id: str) -> str:
        """Get GO term namespace (MF, BP, or CC)"""
        return self.term_namespaces.get(go_id, "")
    
    def get_name(self, go_id: str) -> str:
        """Get GO term name"""
        return self.term_names.get(go_id, "")
    
    def is_obsolete(self, go_id: str) -> bool:
        """Check if term is obsolete"""
        return go_id in self.obsolete_terms
    
    def get_terms_by_namespace(self, namespace: str) -> Set[str]:
        """Get all terms in a namespace"""
        return {
            go_id for go_id, ns in self.term_namespaces.items() 
            if ns == namespace and go_id not in self.obsolete_terms
        }
    
    def calculate_information_content(
        self, 
        term_frequencies: Dict[str, int]
    ) -> Dict[str, float]:
        """
        Calculate information content for GO terms
        IC(t) = -log(P(t)) where P(t) is probability of term
        """
        total_annotations = sum(term_frequencies.values())
        ic_scores = {}
        
        for go_id in self.graph.nodes():
            # Get all descendants (including self)
            descendants = self.get_descendants(go_id, include_self=True)
            
            # Count annotations for this term and all descendants
            count = sum(term_frequencies.get(term, 0) for term in descendants)
            
            # Calculate IC
            if count > 0:
                probability = count / total_annotations
                ic_scores[go_id] = -np.log(probability)
            else:
                ic_scores[go_id] = 0.0
        
        return ic_scores
    
    def save(self, filepath: str):
        """Save GO graph to JSON file"""
        data = {
            'nodes': [
                {
                    'id': node,
                    'name': self.term_names.get(node, ''),
                    'namespace': self.term_namespaces.get(node, ''),
                    'obsolete': node in self.obsolete_terms
                }
                for node in self.graph.nodes()
            ],
            'edges': [
                {
                    'child': u,
                    'parent': v,
                    'relation': data.get('relation', 'is_a')
                }
                for u, v, data in self.graph.edges(data=True)
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'GOGraph':
        """Load GO graph from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        go_graph = cls()
        
        # Add nodes
        for node_data in data['nodes']:
            go_graph.add_term(
                node_data['id'],
                node_data.get('name', ''),
                node_data.get('namespace', ''),
                node_data.get('obsolete', False)
            )
        
        # Add edges
        for edge_data in data['edges']:
            go_graph.add_relationship(
                edge_data['child'],
                edge_data['parent'],
                edge_data.get('relation', 'is_a')
            )
        
        return go_graph


def load_go_hierarchy(obo_file: str) -> GOGraph:
    """
    Load GO hierarchy from OBO format file
    
    Args:
        obo_file: Path to GO OBO file
    
    Returns:
        GOGraph object
    """
    go_graph = GOGraph()
    
    current_term = {}
    
    with open(obo_file, 'r') as f:
        for line in f:
            line = line.strip()
            
            if line == "[Term]":
                # Save previous term
                if current_term:
                    _add_term_to_graph(go_graph, current_term)
                current_term = {}
            
            elif line.startswith("id:"):
                current_term['id'] = line.split("id:")[1].strip()
            
            elif line.startswith("name:"):
                current_term['name'] = line.split("name:")[1].strip()
            
            elif line.startswith("namespace:"):
                namespace = line.split("namespace:")[1].strip()
                # Map to standard abbreviations
                namespace_map = {
                    'molecular_function': 'MF',
                    'biological_process': 'BP',
                    'cellular_component': 'CC'
                }
                current_term['namespace'] = namespace_map.get(namespace, namespace)
            
            elif line.startswith("is_a:"):
                parent = line.split("is_a:")[1].split("!")[0].strip()
                current_term.setdefault('parents', []).append(parent)
            
            elif line.startswith("is_obsolete:"):
                current_term['obsolete'] = "true" in line.lower()
    
    # Add last term
    if current_term:
        _add_term_to_graph(go_graph, current_term)
    
    return go_graph


def _add_term_to_graph(go_graph: GOGraph, term_data: Dict):
    """Helper function to add term to graph"""
    go_id = term_data.get('id')
    if not go_id:
        return
    
    go_graph.add_term(
        go_id,
        term_data.get('name', ''),
        term_data.get('namespace', ''),
        term_data.get('obsolete', False)
    )
    
    # Add parent relationships
    for parent in term_data.get('parents', []):
        go_graph.add_relationship(go_id, parent)


def propagate_annotations(
    annotations: Set[str], 
    go_graph: GOGraph
) -> Set[str]:
    """
    Propagate GO annotations up the hierarchy
    If a protein has a child term, it also has all parent terms
    
    Args:
        annotations: Set of GO term IDs
        go_graph: GO hierarchy graph
    
    Returns:
        Expanded set of GO terms including ancestors
    """
    propagated = set()
    
    for go_id in annotations:
        # Add the term itself
        propagated.add(go_id)
        
        # Add all ancestors
        ancestors = go_graph.get_ancestors(go_id, include_self=False)
        propagated.update(ancestors)
    
    return propagated


def get_go_ancestors(go_id: str, go_graph: GOGraph) -> Set[str]:
    """Get all ancestor GO terms"""
    return go_graph.get_ancestors(go_id, include_self=False)


def enforce_hierarchy_consistency(
    predictions: Dict[str, float],
    go_graph: GOGraph,
    method: str = "max"
) -> Dict[str, float]:
    """
    Ensure predictions respect GO hierarchy
    Parent terms should have scores >= child terms
    
    Args:
        predictions: Dictionary of GO term -> confidence score
        go_graph: GO hierarchy graph
        method: 'max' (parent = max of children) or 'propagate' (child -> parent)
    
    Returns:
        Corrected predictions
    """
    corrected = predictions.copy()
    
    if method == "max":
        # Iterate through terms in topological order (children first)
        for go_id in nx.topological_sort(go_graph.graph):
            if go_id not in corrected:
                continue
            
            # Get parents
            parents = go_graph.get_parents(go_id)
            child_score = corrected[go_id]
            
            # Ensure parent scores are at least as high as child
            for parent in parents:
                if parent in corrected:
                    corrected[parent] = max(corrected[parent], child_score)
                else:
                    corrected[parent] = child_score
    
    elif method == "propagate":
        # Propagate scores from children to parents
        for go_id, score in predictions.items():
            ancestors = go_graph.get_ancestors(go_id, include_self=False)
            for ancestor in ancestors:
                if ancestor in corrected:
                    corrected[ancestor] = max(corrected[ancestor], score)
                else:
                    corrected[ancestor] = score
    
    return corrected


def parse_gaf_file(gaf_file: str, evidence_codes: Optional[Set[str]] = None) -> Dict[str, Set[str]]:
    """
    Parse Gene Association Format (GAF) file
    
    Args:
        gaf_file: Path to GAF file
        evidence_codes: Set of evidence codes to include (None = all)
    
    Returns:
        Dictionary mapping protein IDs to GO term sets
    """
    annotations = defaultdict(set)
    
    with open(gaf_file, 'r') as f:
        for line in f:
            # Skip comments
            if line.startswith('!'):
                continue
            
            fields = line.strip().split('\t')
            if len(fields) < 7:
                continue
            
            protein_id = fields[1]  # DB Object ID
            go_id = fields[4]       # GO ID
            evidence = fields[6]    # Evidence code
            
            # Filter by evidence code if specified
            if evidence_codes is None or evidence in evidence_codes:
                annotations[protein_id].add(go_id)
    
    return dict(annotations)


import numpy as np

def calculate_semantic_similarity(
    term1: str,
    term2: str,
    go_graph: GOGraph,
    ic_scores: Dict[str, float]
) -> float:
    """
    Calculate semantic similarity between two GO terms using Resnik's method
    
    Args:
        term1: First GO term
        term2: Second GO term
        go_graph: GO hierarchy
        ic_scores: Information content scores
    
    Returns:
        Semantic similarity score
    """
    # Get common ancestors
    ancestors1 = go_graph.get_ancestors(term1, include_self=True)
    ancestors2 = go_graph.get_ancestors(term2, include_self=True)
    common_ancestors = ancestors1 & ancestors2
    
    if not common_ancestors:
        return 0.0
    
    # Find most informative common ancestor (MICA)
    max_ic = max(ic_scores.get(ancestor, 0.0) for ancestor in common_ancestors)
    
    return max_ic


def namespace_to_full_name(namespace: str) -> str:
    """Convert namespace abbreviation to full name"""
    mapping = {
        'MF': 'Molecular Function',
        'BP': 'Biological Process',
        'CC': 'Cellular Component'
    }
    return mapping.get(namespace, namespace)


def full_name_to_namespace(full_name: str) -> str:
    """Convert full name to namespace abbreviation"""
    mapping = {
        'molecular function': 'MF',
        'molecular_function': 'MF',
        'biological process': 'BP',
        'biological_process': 'BP',
        'cellular component': 'CC',
        'cellular_component': 'CC'
    }
    return mapping.get(full_name.lower(), full_name)

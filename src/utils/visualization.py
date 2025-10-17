"""Visualization utilities for protein function prediction"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_metrics: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    """Plot training and validation curves"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    axes[0].plot(train_losses, label='Train Loss', linewidth=2)
    axes[0].plot(val_losses, label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Metrics curves
    for metric_name, values in val_metrics.items():
        axes[1].plot(values, label=metric_name, linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Validation Metrics')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None
):
    """Plot confusion matrix"""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_precision_recall_curve(
    precisions: List[float],
    recalls: List[float],
    thresholds: List[float],
    save_path: Optional[str] = None
):
    """Plot precision-recall curve"""
    plt.figure(figsize=(10, 6))
    plt.plot(recalls, precisions, linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True, alpha=0.3)
    
    # Mark F-max point
    f_scores = [2 * p * r / (p + r) if (p + r) > 0 else 0 
                for p, r in zip(precisions, recalls)]
    max_f_idx = np.argmax(f_scores)
    plt.plot(recalls[max_f_idx], precisions[max_f_idx], 'ro', markersize=10,
             label=f'F-max = {f_scores[max_f_idx]:.3f}')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_go_term_distribution(
    go_term_counts: Dict[str, int],
    top_n: int = 20,
    save_path: Optional[str] = None
):
    """Plot GO term frequency distribution"""
    # Sort by count
    sorted_terms = sorted(go_term_counts.items(), key=lambda x: x[1], reverse=True)
    top_terms = sorted_terms[:top_n]
    
    terms, counts = zip(*top_terms)
    
    plt.figure(figsize=(12, 6))
    plt.barh(range(len(terms)), counts)
    plt.yticks(range(len(terms)), terms)
    plt.xlabel('Frequency')
    plt.title(f'Top {top_n} GO Terms by Frequency')
    plt.gca().invert_yaxis()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_prediction_confidence_distribution(
    predictions: Dict[str, float],
    save_path: Optional[str] = None
):
    """Plot distribution of prediction confidence scores"""
    scores = list(predictions.values())
    
    plt.figure(figsize=(10, 6))
    plt.hist(scores, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.title('Prediction Confidence Distribution')
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    mean_score = np.mean(scores)
    median_score = np.median(scores)
    plt.axvline(mean_score, color='r', linestyle='--', label=f'Mean: {mean_score:.3f}')
    plt.axvline(median_score, color='g', linestyle='--', label=f'Median: {median_score:.3f}')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_benchmark_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None
):
    """Plot benchmark comparison across methods"""
    methods = list(results.keys())
    metrics = list(next(iter(results.values())).keys())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(metrics))
    width = 0.8 / len(methods)
    
    for i, method in enumerate(methods):
        values = [results[method].get(metric, 0) for metric in metrics]
        ax.bar(x + i * width, values, width, label=method)
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Benchmark Comparison')
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(metrics, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_go_hierarchy_interactive(
    go_graph,
    go_terms: List[str],
    predictions: Optional[Dict[str, float]] = None,
    save_path: Optional[str] = None
):
    """Create interactive GO hierarchy visualization using Plotly"""
    import networkx as nx
    
    # Create subgraph with relevant terms
    subgraph = go_graph.graph.subgraph(go_terms)
    
    # Calculate layout
    pos = nx.spring_layout(subgraph, k=2, iterations=50)
    
    # Create edges
    edge_trace = []
    for edge in subgraph.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=0.5, color='#888'),
                hoverinfo='none',
                showlegend=False
            )
        )
    
    # Create nodes
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    
    for node in subgraph.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        name = go_graph.get_name(node)
        namespace = go_graph.get_namespace(node)
        text = f"{node}<br>{name}<br>Domain: {namespace}"
        
        if predictions and node in predictions:
            text += f"<br>Confidence: {predictions[node]:.3f}"
            node_color.append(predictions[node])
        else:
            node_color.append(0.5)
        
        node_text.append(text)
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers',
        hoverinfo='text',
        text=node_text,
        marker=dict(
            showscale=True,
            colorscale='YlOrRd',
            size=10,
            color=node_color,
            colorbar=dict(
                thickness=15,
                title='Confidence',
                xanchor='left',
                titleside='right'
            ),
            line=dict(width=2, color='white')
        )
    )
    
    # Create figure
    fig = go.Figure(
        data=edge_trace + [node_trace],
        layout=go.Layout(
            title='GO Term Hierarchy',
            showlegend=False,
            hovermode='closest',
            margin=dict(b=0, l=0, r=0, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig


def plot_feature_importance(
    feature_names: List[str],
    importance_scores: np.ndarray,
    top_n: int = 20,
    save_path: Optional[str] = None
):
    """Plot feature importance scores"""
    # Sort by importance
    indices = np.argsort(importance_scores)[-top_n:]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importance_scores[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance Score')
    plt.title(f'Top {top_n} Feature Importance')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_sequence_length_distribution(
    sequence_lengths: List[int],
    save_path: Optional[str] = None
):
    """Plot distribution of sequence lengths"""
    plt.figure(figsize=(10, 6))
    plt.hist(sequence_lengths, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Sequence Length')
    plt.ylabel('Frequency')
    plt.title('Protein Sequence Length Distribution')
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    mean_len = np.mean(sequence_lengths)
    median_len = np.median(sequence_lengths)
    plt.axvline(mean_len, color='r', linestyle='--', label=f'Mean: {mean_len:.0f}')
    plt.axvline(median_len, color='g', linestyle='--', label=f'Median: {median_len:.0f}')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# Set default style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

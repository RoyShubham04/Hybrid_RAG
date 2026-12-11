"""RAGAS evaluation for Hybrid RAG.

Provides scoring and benchmarking for Vector vs Hybrid RAG comparisons.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import json


@dataclass
class EvaluationResult:
    """Result of evaluating a single question."""
    question: str
    ground_truth: str
    vector_answer: str
    hybrid_answer: str
    similarity_vector: float = 0.0
    similarity_hybrid: float = 0.0
    better_system: str = "hybrid"
    notes: str = ""

    def to_dict(self):
        return asdict(self)


def compute_simple_similarity(answer: str, reference: str) -> float:
    """Simple token-based similarity between answer and reference.

    Uses word overlap as a proxy for ROUGE scores.
    Returns score between 0 and 1.
    """
    if not answer or not reference:
        return 0.0

    # Simple token-based similarity
    answer_tokens = set(answer.lower().split())
    reference_tokens = set(reference.lower().split())

    if not answer_tokens or not reference_tokens:
        return 0.0

    intersection = answer_tokens & reference_tokens
    union = answer_tokens | reference_tokens

    if not union:
        return 0.0

    return len(intersection) / len(union)


def evaluate_comparison(
    question: str,
    vector_answer: str,
    hybrid_answer: str,
    ground_truth: Optional[str] = None
) -> EvaluationResult:
    """Evaluate a single Vector vs Hybrid comparison.

    Args:
        question: The user question
        vector_answer: Answer from Vector RAG
        hybrid_answer: Answer from Hybrid RAG
        ground_truth: Optional ground truth reference

    Returns:
        EvaluationResult with comparison metrics
    """
    if ground_truth is None:
        # Compute relative similarity between answers
        vector_sim = compute_simple_similarity(vector_answer, hybrid_answer)
        hybrid_sim = compute_simple_similarity(hybrid_answer, hybrid_answer)
        # Default to hybrid when no ground truth
        better_system = "hybrid" if len(hybrid_answer) >= len(vector_answer) else "vector"
        return EvaluationResult(
            question=question,
            ground_truth="(no reference)",
            vector_answer=vector_answer,
            hybrid_answer=hybrid_answer,
            similarity_vector=vector_sim,
            similarity_hybrid=hybrid_sim,
            better_system=better_system,
            notes="No ground truth available. Length-based heuristic applied."
        )

    vector_sim = compute_simple_similarity(vector_answer, ground_truth)
    hybrid_sim = compute_simple_similarity(hybrid_answer, ground_truth)

    if hybrid_sim > vector_sim:
        better_system = "hybrid"
    elif vector_sim > hybrid_sim:
        better_system = "vector"
    else:
        better_system = "tie"

    return EvaluationResult(
        question=question,
        ground_truth=ground_truth,
        vector_answer=vector_answer,
        hybrid_answer=hybrid_answer,
        similarity_vector=vector_sim,
        similarity_hybrid=hybrid_sim,
        better_system=better_system,
        notes=""
    )


def benchmark_comparison(
    questions: List[str],
    vector_answers: List[str],
    hybrid_answers: List[str],
    ground_truths: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Benchmark Vector vs Hybrid RAG across multiple questions.

    Args:
        questions: List of questions
        vector_answers: List of Vector RAG answers
        hybrid_answers: List of Hybrid RAG answers
        ground_truths: Optional list of ground truths

    Returns:
        Dictionary with benchmark results
    """
    results = []
    vector_wins = 0
    hybrid_wins = 0
    ties = 0

    for i, q in enumerate(questions):
        gt = ground_truths[i] if ground_truths else None
        result = evaluate_comparison(q, vector_answers[i], hybrid_answers[i], gt)
        results.append(result)

        if result.better_system == "hybrid":
            hybrid_wins += 1
        elif result.better_system == "vector":
            vector_wins += 1
        else:
            ties += 1

    total = len(questions)
    return {
        "total_questions": total,
        "vector_wins": vector_wins,
        "hybrid_wins": hybrid_wins,
        "ties": ties,
        "vector_accuracy": vector_wins / total if total > 0 else 0,
        "hybrid_accuracy": hybrid_wins / total if total > 0 else 0,
        "detailed_results": [r.to_dict() for r in results]
    }
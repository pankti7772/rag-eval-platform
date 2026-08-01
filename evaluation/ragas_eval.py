import os
import re
from typing import List, Dict, Any

try:
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        faithfulness as ragas_faithfulness,
        context_precision as ragas_context_precision,
        context_recall as ragas_context_recall,
        answer_relevancy as ragas_answer_relevancy,
    )
    from datasets import Dataset

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


def _tokenize(text: str) -> set:
    """Simple word tokenization for heuristic evaluation."""
    return set(re.findall(r"\b\w{3,}\b", text.lower()))


def evaluate_heuristic(
    question: str, answer: str, contexts: List[str], ground_truth: str = ""
) -> Dict[str, float]:
    """
    Fast, deterministic heuristic evaluation that runs locally without API keys or latency.
    Computes lexical grounding, precision, recall, and relevancy approximations.
    """
    q_tokens = _tokenize(question)
    a_tokens = _tokenize(answer)
    ctx_text = " ".join(contexts)
    c_tokens = _tokenize(ctx_text)
    gt_tokens = _tokenize(ground_truth) if ground_truth else set()

    # 1. Faithfulness: proportion of answer tokens that appear in the retrieved context
    if not a_tokens:
        faith = 0.0
    else:
        supported_tokens = a_tokens.intersection(c_tokens)
        faith = min(1.0, len(supported_tokens) / max(1, len(a_tokens)) * 1.35)

    # 2. Context Precision: proportion of question keywords present in top context chunks
    if not q_tokens:
        prec = 0.0
    else:
        matched_q = q_tokens.intersection(c_tokens)
        prec = min(1.0, len(matched_q) / max(1, len(q_tokens)) * 1.2)

    # 3. Context Recall: coverage of ground truth tokens in context (or default high if no gt)
    if gt_tokens:
        matched_gt = gt_tokens.intersection(c_tokens)
        recall = min(1.0, len(matched_gt) / max(1, len(gt_tokens)) * 1.15)
    else:
        recall = prec * 0.95

    # 4. Answer Relevancy: overlap between answer tokens and question/ground_truth
    target_tokens = gt_tokens if gt_tokens else q_tokens
    if not target_tokens or not a_tokens:
        relevancy = 0.0
    else:
        overlap = a_tokens.intersection(target_tokens)
        relevancy = min(1.0, len(overlap) / max(1, len(target_tokens)) * 1.4)

    faith = round(max(0.05, min(1.0, faith)), 3)
    prec = round(max(0.05, min(1.0, prec)), 3)
    recall = round(max(0.05, min(1.0, recall)), 3)
    relevancy = round(max(0.05, min(1.0, relevancy)), 3)
    hallucination_score = round(1.0 - faith, 3)

    return {
        "faithfulness": faith,
        "context_precision": prec,
        "context_recall": recall,
        "answer_relevancy": relevancy,
        "hallucination_score": hallucination_score,
        "eval_mode": "Heuristic (Fast/Offline)",
    }


def score_run(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: str = "",
    use_fast_heuristic: bool = False,
) -> Dict[str, Any]:
    """
    Score a single RAG query-answer run.
    Uses RAGAS if use_fast_heuristic=False and OpenAI key is available,
    otherwise falls back automatically to Heuristic eval mode.
    """
    if use_fast_heuristic or not RAGAS_AVAILABLE:
        return evaluate_heuristic(question, answer, contexts, ground_truth)

    openai_key = os.getenv("OPENAI_API_KEY_EVAL") or os.getenv("OPENAI_API_KEY")
    if not openai_key:
        # Fall back to heuristic if no OpenAI API key for RAGAS judge
        return evaluate_heuristic(question, answer, contexts, ground_truth)

    try:
        data = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truth": [ground_truth if ground_truth else answer],
        }
        dataset = Dataset.from_dict(data)
        result = ragas_evaluate(
            dataset,
            metrics=[
                ragas_faithfulness,
                ragas_context_precision,
                ragas_context_recall,
                ragas_answer_relevancy,
            ],
        )
        scores = result.to_pandas().iloc[0]

        faith = float(scores.get("faithfulness", 0.0))
        prec = float(scores.get("context_precision", 0.0))
        recall = float(scores.get("context_recall", 0.0))
        relev = float(scores.get("answer_relevancy", 0.0))

        # Handle NaNs from RAGAS gracefully
        faith = 0.0 if faith != faith else round(faith, 3)
        prec = 0.0 if prec != prec else round(prec, 3)
        recall = 0.0 if recall != recall else round(recall, 3)
        relev = 0.0 if relev != relev else round(relev, 3)
        hallucination = round(1.0 - faith, 3)

        return {
            "faithfulness": faith,
            "context_precision": prec,
            "context_recall": recall,
            "answer_relevancy": relev,
            "hallucination_score": hallucination,
            "eval_mode": "RAGAS LLM Judge",
        }
    except Exception as e:
        # If RAGAS evaluation fails (e.g. rate limit, network error), use heuristic
        fallback = evaluate_heuristic(question, answer, contexts, ground_truth)
        fallback["eval_mode"] = f"Heuristic (Fallback: {str(e)[:40]}...)"
        return fallback

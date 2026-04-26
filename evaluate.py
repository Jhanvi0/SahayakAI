"""
evaluate.py
-----------
Evaluates the RAG system using:
  - BLEU score     (how close the answer is to reference)
  - ROUGE-L score  (longest common subsequence overlap)
  - Recall@K       (were relevant chunks retrieved?)
  - Answer length  (simple sanity check)

Usage (standalone):
    python evaluate.py
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()


# ── Inline implementations (no extra install needed) ─────────────────────────

def simple_bleu(reference: str, hypothesis: str) -> float:
    """
    Simplified unigram BLEU score.
    Real BLEU uses n-grams — this is a lightweight version for the project.
    """
    ref_tokens  = reference.lower().split()
    hyp_tokens  = hypothesis.lower().split()

    if not hyp_tokens:
        return 0.0

    ref_set  = set(ref_tokens)
    matches  = sum(1 for t in hyp_tokens if t in ref_set)
    precision = matches / len(hyp_tokens)

    # Brevity penalty
    bp = min(1.0, len(hyp_tokens) / max(len(ref_tokens), 1))
    return round(bp * precision, 4)


def simple_rouge_l(reference: str, hypothesis: str) -> float:
    """
    ROUGE-L: longest common subsequence F1 score.
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not ref_tokens or not hyp_tokens:
        return 0.0

    # LCS using dynamic programming
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i-1] == hyp_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    lcs     = dp[m][n]
    recall  = lcs / m
    precision = lcs / n
    if precision + recall == 0:
        return 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return round(f1, 4)


def recall_at_k(query: str, source_docs: list, k: int = 5) -> float:
    """
    Recall@K: what fraction of retrieved docs contain query keywords?
    A simple proxy — real Recall@K needs labelled ground truth.
    """
    if not source_docs:
        return 0.0

    keywords    = set(query.lower().split())
    stop_words  = {"is", "the", "a", "an", "of", "for", "in", "and", "to", "what", "how", "can", "i"}
    keywords   -= stop_words

    hits = 0
    for doc in source_docs[:k]:
        doc_text = doc.page_content.lower()
        if any(kw in doc_text for kw in keywords):
            hits += 1

    return round(hits / min(k, len(source_docs)), 4)


def evaluate_response(query: str, answer: str, source_docs: list, reference: str = "") -> dict:
    """
    Full evaluation of a single query-answer pair.

    Args:
        query:       The user's question
        answer:      The LLM's generated answer
        source_docs: Retrieved documents from ChromaDB
        reference:   Optional ground truth answer (for BLEU/ROUGE)

    Returns:
        dict with all metric scores
    """
    scores = {
        "query":              query,
        "answer_length":      len(answer.split()),
        "sources_retrieved":  len(source_docs),
        "recall_at_k":        recall_at_k(query, source_docs),
    }

    if reference:
        scores["bleu"]   = simple_bleu(reference, answer)
        scores["rouge_l"] = simple_rouge_l(reference, answer)
    else:
        scores["bleu"]   = "N/A (no reference provided)"
        scores["rouge_l"] = "N/A (no reference provided)"

    return scores


# ── Test dataset for batch evaluation ────────────────────────────────────────
TEST_QUESTIONS = [
    {
        "query": "What is PM Awas Yojana?",
        "reference": "PM Awas Yojana is a housing scheme by the Indian government to provide affordable housing to urban poor."
    },
    {
        "query": "Who is eligible for Jan Dhan Yojana?",
        "reference": "Any Indian citizen who does not have a bank account is eligible for Jan Dhan Yojana."
    },
    {
        "query": "What is PM Kisan Samman Nidhi?",
        "reference": "PM Kisan provides financial support of Rs 6000 per year to small and marginal farmers."
    },
]


def run_batch_evaluation(chain):
    """
    Run evaluation on the full test set and print a report.
    Call this from the command line.
    """
    print("\n" + "="*60)
    print("  SAHAYAKAI — RAG EVALUATION REPORT")
    print("="*60)

    all_scores = []
    for test in TEST_QUESTIONS:
        print(f"\n📋 Query: {test['query']}")
        try:
            result  = chain.invoke({"query": test["query"]})
            answer  = result.get("result", "")
            sources = result.get("source_documents", [])
            scores  = evaluate_response(test["query"], answer, sources, test["reference"])

            print(f"   Answer (first 100 chars): {answer[:100]}...")
            print(f"   BLEU:              {scores['bleu']}")
            print(f"   ROUGE-L:           {scores['rouge_l']}")
            print(f"   Recall@K:          {scores['recall_at_k']}")
            print(f"   Answer length:     {scores['answer_length']} words")
            print(f"   Sources retrieved: {scores['sources_retrieved']}")
            all_scores.append(scores)

        except Exception as e:
            print(f"   ❌ Error: {e}")

    # Average scores
    numeric_bleu   = [s["bleu"] for s in all_scores if isinstance(s.get("bleu"), float)]
    numeric_rouge  = [s["rouge_l"] for s in all_scores if isinstance(s.get("rouge_l"), float)]
    numeric_recall = [s["recall_at_k"] for s in all_scores if isinstance(s.get("recall_at_k"), float)]

    print("\n" + "-"*60)
    print("  AVERAGE SCORES")
    print("-"*60)
    if numeric_bleu:
        print(f"  Avg BLEU:     {sum(numeric_bleu)/len(numeric_bleu):.4f}")
    if numeric_rouge:
        print(f"  Avg ROUGE-L:  {sum(numeric_rouge)/len(numeric_rouge):.4f}")
    if numeric_recall:
        print(f"  Avg Recall@K: {sum(numeric_recall)/len(numeric_recall):.4f}")
    print("="*60)

    # Save report to JSON
    with open("evaluation_report.json", "w") as f:
        json.dump(all_scores, f, indent=2)
    print("\n✅ Report saved to evaluation_report.json")


if __name__ == "__main__":
    from rag_chain import build_rag_chain
    chain = build_rag_chain()
    run_batch_evaluation(chain)

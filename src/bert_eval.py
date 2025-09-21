from bert_score import score
import torch

def compute_bertscore(summary: str, reference: str):
    """
    Computes BERTScore between generated summary and reference text.
    summary: generated text (string)
    reference: ground truth text (string)
    """
    P, R, F1 = score(
        [summary],
        [reference],
        lang="en",
        model_type="bert-base-uncased",
        verbose=True,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    return {
        "Precision": P.item(),
        "Recall": R.item(),
        "F1": F1.item()
    }

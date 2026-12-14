#########################################################################################
# Name: vqa_accuracy
# Description: Shared evaluation: normalized exact-match accuracy, by
#   question type and overall.
#
#########################################################################################

import numpy as np

from src.pathvqa import clean_answer

def indices_to_answers(pred_idx, answer_to_idx):
    """ Takes predicted class indices back to answer text using shared
     vocabulary.
    """
    idx_to_ans = list(answer_to_idx)
    return [idx_to_ans[i] for i in pred_idx]


def exact_match_accuracy(pred_ans, true_ans, is_yes_no):
    """ Normalized exact-match acc, overall and split by yes_no vs open ended
     Takes answer text, and therefore works for any model. Answers outside the
     vocabulary cannot be predicted and counted as wrong.
    """
    pred = np.array([clean_answer(a) for a in pred_ans])
    true = np.array([clean_answer(a) for a in true_ans])
    yes_no = np.asarray(is_yes_no, dtype=bool)
    correct = pred == true

    return {
        "overall": float(correct.mean()),
        "yes_no": float(correct[yes_no].mean()),
        "open_ended": float(correct[~yes_no].mean()),
        "counts": {"overall": int(correct.size), "yes_no": int(yes_no.sum()),
                   "open_ended": int((~yes_no).sum())
        },
        "correct": correct, # per-question True/Fals for error analysis
    }


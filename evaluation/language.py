"""Per-report language scores for RadGenome-ChestCT and CTRG-Chest-548K."""

import re
import string
from collections import Counter

import numpy as np
from nltk import ngrams, word_tokenize
from nltk.translate.bleu_score import SmoothingFunction, brevity_penalty, sentence_bleu
from nltk.translate.meteor_score import single_meteor_score
from rouge_score.rouge_scorer import RougeScorer


METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L")
ROUGE = RougeScorer(["rougeL"], use_stemmer=False)
PUNCTUATION = str.maketrans("", "", "\"/\\'.,?;*!%^&_+():<=>@[]{}")
SPACING = str.maketrans({c: f" {c} " for c in string.punctuation if c not in "'.,-"})


def _clean(text):
    text = text.replace("\n", " ")
    for char, count in [("_", 7), (" ", 6), (".", 8)]:
        for _ in range(count):
            text = text.replace(char * 2, char)
    text = text.replace("1. ", "")
    for prefix in [". ", " "]:
        for index in range(2, 6):
            text = text.replace(f"{prefix}{index}. ", ". ")
    sentences = text.strip().lower().split(". ")
    return " . ".join(s.translate(PUNCTUATION).strip() for s in sentences) + " ."


def _radgenome(reference, report):
    ref, gen = _clean(reference), _clean(report)
    a, b = ref.split(), gen.split()
    # The original RadGenome evaluation uses rounded trigram weights.
    weights = [(1,), (0.5,) * 2, (0.33,) * 3, (0.25,) * 4]
    bleu = sentence_bleu([a], b, weights=weights, smoothing_function=SmoothingFunction().method1)
    return [*bleu, single_meteor_score(a, b), ROUGE.score(ref, gen)["rougeL"].fmeasure]


def _tokens_13a(text):
    text = text.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    for key, char in [("&quot;", '"'), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")]:
        text = text.replace(key, char)
    return re.sub(r"(?<![0-9])[.,]|[.,](?![0-9])|(?<=[0-9])-", r" \g<0> ",
                  text.translate(SPACING)).split()


def _ctrg(reference, report):
    a, b = _tokens_13a(reference), _tokens_13a(report)
    penalty = brevity_penalty(len(a), len(b))
    product = 1.0
    bleu = []
    for order in range(1, 5):
        target, predicted = Counter(ngrams(a, order)), Counter(ngrams(b, order))
        product *= ((target & predicted).total() + 1) / (predicted.total() + 1)
        bleu.append(penalty * product ** (1 / order))
    meteor = single_meteor_score(word_tokenize(reference), word_tokenize(report))
    return [*bleu, meteor, ROUGE.score(reference, report)["rougeL"].fmeasure]


def language_metrics(dataset, references, reports):
    """Return the mean of the per-report scores on a 0–1 scale."""
    score = {"radgenome": _radgenome, "ctrg": _ctrg}[dataset]
    scores = [score(ref, gen) for ref, gen in zip(references, reports, strict=True)]
    return dict(zip(METRICS, np.mean(scores, axis=0).tolist()))

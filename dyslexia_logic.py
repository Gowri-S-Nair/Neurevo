# ----------------------------
# DYSLEXIA LOGIC (COMPATIBLE VERSION)
# ----------------------------
from spellchecker import SpellChecker
from metaphone import doublemetaphone
from wordfreq import zipf_frequency
import nltk
import re

# Download ALL required NLTK resources at startup
_NLTK_RESOURCES = [
    ('tokenizers/punkt',                       'punkt'),
    ('tokenizers/punkt_tab',                   'punkt_tab'),
    ('taggers/averaged_perceptron_tagger',      'averaged_perceptron_tagger'),
    ('taggers/averaged_perceptron_tagger_eng',  'averaged_perceptron_tagger_eng'),
]

for resource_path, resource_name in _NLTK_RESOURCES:
    try:
        nltk.data.find(resource_path)
    except LookupError:
        try:
            nltk.download(resource_name, quiet=True)
        except Exception:
            pass


def _safe_word_tokenize(text):
    try:
        return nltk.word_tokenize(text)
    except Exception:
        return re.findall(r"\b\w+\b", text)


def _safe_pos_tag(tokens):
    try:
        return nltk.pos_tag(tokens)
    except Exception:
        return [(tok, 'NN') for tok in tokens]


spell = SpellChecker()


# ----------------------------
# CORE FUNCTIONS
# ----------------------------

def _levenshtein_distance(a, b):
    a, b = str(a), str(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur_row = [i]
        for j, cb in enumerate(b, start=1):
            insert_cost = prev_row[j] + 1
            delete_cost = cur_row[j - 1] + 1
            replace_cost = prev_row[j - 1] + (ca != cb)
            cur_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = cur_row
    return prev_row[-1]


def detect_spelling_errors(text, original_text=None):
    errors = []
    orig_words = [w.lower() for w in re.findall(r"\b\w+\b", original_text)] if original_text else []

    for i, word in enumerate(text.split()):
        clean = re.sub(r'[^a-zA-Z]', '', word)
        if not clean:
            continue

        user_word = clean.lower()
        orig_word = orig_words[i] if i < len(orig_words) else None

        if user_word not in spell:
            errors.append({
                "word": clean,
                "suggestion": spell.correction(clean),
                "candidates": list(spell.candidates(clean) or [])
            })
            continue

        if orig_word and user_word != orig_word:
            distance = _levenshtein_distance(user_word, orig_word)
            if distance <= 2:
                errors.append({
                    "word": clean,
                    "suggestion": orig_word,
                    "candidates": list(spell.candidates(clean) or []),
                    "original": orig_word,
                    "distance": distance
                })

    return errors


def metaphone_code(word):
    return doublemetaphone(word)[0]


def phonetic_confusion(word, suggestion):
    if not suggestion:
        return False
    return metaphone_code(word) == metaphone_code(suggestion)


REV = {'b': 'd', 'd': 'b', 'p': 'q', 'q': 'p',
       'm': 'w', 'w': 'm', 'n': 'u', 'u': 'n'}


def detect_letter_reversals(user_word, original_word=None):
    """Detect likely single-character reversals (b/d, p/q, m/w, n/u)."""
    reversals = []

    if original_word:
        min_len = min(len(user_word), len(original_word))
        for i in range(min_len):
            uw = user_word[i].lower()
            ow = original_word[i].lower()
            if uw != ow and uw in REV and REV[uw] == ow:
                reversals.append({'position': i, 'found': uw, 'expected': ow})

        if reversals:
            return reversals

    # Fallback: detect any self-contained reversal patterns in the word.
    for ch in user_word.lower():
        if ch in REV and REV[ch] in user_word.lower():
            reversals.append({'found': ch, 'counterpart': REV[ch]})

    return reversals if reversals else None


def detect_word_order_errors(original_text, user_text):
    """Detect word-order / word-swap errors by comparing the user text to the original text."""
    orig_words = [w.lower() for w in re.findall(r"\b\w+\b", original_text)]
    user_words = [w.lower() for w in re.findall(r"\b\w+\b", user_text)]

    if not orig_words or not user_words:
        return []

    from collections import defaultdict, deque

    orig_positions = defaultdict(deque)
    for i, w in enumerate(orig_words):
        orig_positions[w].append(i)

    alignment = []  # list of (user_index, word, orig_index_or_none)
    for i, w in enumerate(user_words):
        if orig_positions[w]:
            alignment.append((i, w, orig_positions[w].popleft()))
        else:
            alignment.append((i, w, None))

    errors = []

    # Adjacent swaps where words exist in reversed consecutive order.
    for i in range(len(alignment) - 1):
        _, w1, idx1 = alignment[i]
        _, w2, idx2 = alignment[i + 1]
        if idx1 is not None and idx2 is not None and idx1 == idx2 + 1:
            errors.append({
                "type"    : "word_swap",
                "position": i,
                "found"   : f"{w1} {w2}",
                "expected": f"{w2} {w1}",
            })

    # Positional drift for words placed far from expected position.
    for user_idx, w, orig_idx in alignment:
        if orig_idx is not None and abs(orig_idx - user_idx) > 1:
            errors.append({
                "type"        : "word_order",
                "position"    : user_idx,
                "found_word"  : w,
                "expected_at" : orig_idx,
                "actual_at"   : user_idx,
            })

    # De-duplicate by type and word, preserving first discovery.
    seen = set()
    unique = []
    for e in errors:
        key = (e["type"], e.get("found", e.get("found_word", "")))
        if key not in seen:
            seen.add(key)
            unique.append(e)

    return unique


def detect_spacing(text):
    return {
        "double_spaces" : len(re.findall(r'\s{2,}', text)),
        "missing_spaces": len(re.findall(r'[a-z][A-Z]', text))
    }


def age_norm_penalty(word, age):
    freq = zipf_frequency(word.lower(), "en")

    if age <= 6:
        threshold = 4.5
    elif age <= 9:
        threshold = 4.0
    elif age <= 12:
        threshold = 3.5
    else:
        threshold = 3.0

    if freq >= threshold:
        return 0

    return (threshold - freq) * 2


def classify_errors(text, original_text=""):
    """
    Classify all error types in user_text.
    Pass original_text to enable word-order comparison.
    """
    spelling_errors = detect_spelling_errors(text, original_text)
    orig_words = [w.lower() for w in re.findall(r"\b\w+\b", original_text)] if original_text else []
    classification  = []

    for i, e in enumerate(spelling_errors):
        w, s = e["word"], e["suggestion"]
        original_word = None
        if i < len(orig_words):
            original_word = orig_words[i]

        if phonetic_confusion(w, s):
            cls = "phonetic_confusion"
        elif original_word and detect_letter_reversals(w, original_word):
            cls = "letter_reversal"
        elif detect_letter_reversals(w):
            cls = "letter_reversal"
        else:
            cls = "spelling_error"

        classification.append({"word": w, "type": cls, "suggestion": s})

    spacing = detect_spacing(text)
    if spacing["double_spaces"] or spacing["missing_spaces"]:
        classification.append({"type": "spacing_error", "details": spacing})

    # Word-order: use original comparison when available
    if original_text:
        wo = detect_word_order_errors(original_text, text)
    else:
        wo = []

    for item in wo:
        classification.append({"type": "word_order_error", "details": item})

    return classification


def writing_irregularity_score(text, age, original_text=""):
    errors      = classify_errors(text, original_text)
    total_words = len(text.split())

    difficulty_penalty = sum(age_norm_penalty(w, age) for w in text.split())

    score = (
        40 * (len(errors) / (total_words or 1)) +
        20 * sum(1 for e in errors if e["type"] == "phonetic_confusion") +
        20 * sum(1 for e in errors if e["type"] == "letter_reversal") +
        10 * sum(1 for e in errors if e["type"] == "word_order_error") +
        10 * sum(1 for e in errors if e["type"] == "spacing_error") +
        difficulty_penalty
    )

    return min(score, 100)


def classify_irregularity_level(wis, age):
    if age <= 7:
        if wis <= 15: return "Normal"
        if wis <= 30: return "Mild"
        if wis <= 45: return "Moderate"
        return "High"

    if age <= 10:
        if wis <= 10: return "Normal"
        if wis <= 25: return "Mild"
        if wis <= 40: return "Moderate"
        return "High"

    if age <= 15:
        if wis <= 8:  return "Normal"
        if wis <= 20: return "Mild"
        if wis <= 35: return "Moderate"
        return "High"

    return "Unknown"


# ----------------------------
# COMPATIBILITY WRAPPER
# ----------------------------

def analyze_dyslexia_text(original_text, user_text, age, time_taken):
    """
    Analyse user-typed text for dyslexia indicators.
    Always returns a fully-populated dict — never None.
    """
    if not user_text or not user_text.strip():
        user_text = ""

    # Writing speed
    user_words      = user_text.split()
    time_in_minutes = time_taken / 60.0 if time_taken > 0 else 1
    writing_speed_wpm = len(user_words) / time_in_minutes

    # Core analysis — pass original_text so word-order comparison works
    wis          = writing_irregularity_score(user_text, age, original_text) if user_text.strip() else 0
    level        = classify_irregularity_level(wis, age)
    errors       = classify_errors(user_text, original_text) if user_text.strip() else []
    word_order   = detect_word_order_errors(original_text, user_text) if user_text.strip() else []
    spacing_errs = detect_spacing(user_text)

    # Count errors by type
    error_counts = {
        "spelling_error"    : 0,
        "phonetic_confusion": 0,
        "letter_reversal"   : 0,
        "word_order_error"  : 0,
        "spacing_error"     : 1 if (spacing_errs["double_spaces"] > 0 or
                                     spacing_errs["missing_spaces"] > 0) else 0,
    }
    for error in errors:
        if error["type"] in error_counts:
            error_counts[error["type"]] += 1

    # Build human-readable word-order summary for the frontend
    word_order_summary = []
    for wo in word_order:
        if wo.get("type") == "word_swap":
            word_order_summary.append(
                f"Words swapped: '{wo['found']}' → should be '{wo['expected']}'"
            )
        elif wo.get("type") == "word_order":
            word_order_summary.append(
                f"Word '{wo['found_word']}' appears at position {wo['actual_at'] + 1} "
                f"but expected at position {wo['expected_at'] + 1}"
            )

    result = {
        "original_text"    : original_text,
        "user_text"        : user_text,
        "age"              : age,
        "time_taken"       : time_taken,
        "writing_speed_wpm": writing_speed_wpm,
        "total_words"      : len(user_words),

        "error_analysis": {
            "spelling_errors"    : [e for e in errors if "word" in e],
            "error_counts"       : error_counts,
            "spacing_errors"     : spacing_errs,
            "spacing_error_count": spacing_errs["double_spaces"] + spacing_errs["missing_spaces"],
            "word_order_errors"  : word_order,           # raw list for backend/DB
            "word_order_summary" : word_order_summary,   # human-readable for frontend
            "comparison_with_original": {
                "word_count_difference": abs(len(original_text.split()) - len(user_words)),
                "missing_words": [w for w in original_text.split() if w.lower() not in
                                  [u.lower() for u in user_words]],
                "extra_words"  : [w for w in user_words if w.lower() not in
                                  [o.lower() for o in original_text.split()]],
                "position_errors": len(word_order),
            },
            "age_difficulty_penalty": sum(age_norm_penalty(w, age) for w in user_words)
        },

        "scores": {
            "irregularity_score": wis,
            "time_penalty": 15 if writing_speed_wpm < 10 else 8 if writing_speed_wpm < 20 else 0,
            "base_score"  : wis
        },

        "severity"      : level,
        "recommendation": get_recommendation(level)
    }

    return result


def get_recommendation(severity):
    recommendations = {
        "Normal"  : "No significant indicators of dyslexia. Continue regular reading and writing practice.",
        "Mild"    : "Minor irregularities detected. Monitor progress and provide additional reading support.",
        "Moderate": "Moderate indicators detected. Consider professional assessment and structured literacy intervention.",
        "High"    : "Significant indicators detected. Strongly recommend comprehensive evaluation by a specialist.",
        "Severe"  : "Significant indicators detected. Strongly recommend comprehensive evaluation by a specialist.",
    }
    return recommendations.get(severity, "Consult with an educational specialist.")
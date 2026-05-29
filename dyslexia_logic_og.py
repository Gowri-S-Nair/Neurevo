# ----------------------------
# IMPORT LIBRARIES
# ----------------------------
from spellchecker import SpellChecker
from doublemetaphone import doublemetaphone
from wordfreq import zipf_frequency
import nltk
import re

# Download NLTK resources
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

spell = SpellChecker()


# ----------------------------
# SPELLING ERROR DETECTION
# ----------------------------
def detect_spelling_errors(text):
    errors = []
    for word in text.split():
        if word.lower() not in spell:
            errors.append({
                "word": word,
                "suggestion": spell.correction(word),
                "candidates": list(spell.candidates(word))
            })
    return errors


# ----------------------------
# PHONETIC CONFUSION (NO pronouncing)
# ----------------------------
def metaphone_code(word):
    return doublemetaphone(word)[0]

def phonetic_confusion(word, suggestion):
    return metaphone_code(word) == metaphone_code(suggestion)


# ----------------------------
# LETTER REVERSALS
# ----------------------------
REV = {'b': 'd', 'd': 'b', 'p': 'q', 'q': 'p',
       'm': 'w', 'w': 'm', 'n': 'u', 'u': 'n'}

def detect_letter_reversals(word):
    revs = []
    for ch in word:
        if ch in REV and REV[ch] in word:
            revs.append((ch, REV[ch]))
    return revs if revs else None


# ----------------------------
# WORD ORDER ANOMALIES
# ----------------------------
def detect_word_order(text):
    tokens = nltk.word_tokenize(text)
    pos = nltk.pos_tag(tokens)

    anomalies = []
    for i in range(len(pos) - 1):
        if pos[i][1].startswith("VB") and pos[i + 1][1].startswith("NN"):
            anomalies.append((pos[i], pos[i + 1]))
    return anomalies


# ----------------------------
# SPACING ERRORS
# ----------------------------
def detect_spacing(text):
    return {
        "double_spaces": len(re.findall(r'\s{2,}', text)),
        "missing_spaces": len(re.findall(r'[a-z][A-Z]', text))
    }


# ----------------------------
# AGE-BASED WORD DIFFICULTY
# ----------------------------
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


# ----------------------------
# CLASSIFY ERRORS
# ----------------------------
def classify_errors(text):
    spelling_errors = detect_spelling_errors(text)
    classification = []

    for e in spelling_errors:
        w, s = e["word"], e["suggestion"]

        if phonetic_confusion(w, s):
            cls = "phonetic_confusion"
        elif detect_letter_reversals(w):
            cls = "letter_reversal"
        else:
            cls = "spelling_error"

        classification.append({"word": w, "type": cls, "suggestion": s})

    spacing = detect_spacing(text)
    if spacing["double_spaces"] or spacing["missing_spaces"]:
        classification.append({"type": "spacing_error", "details": spacing})

    wo = detect_word_order(text)
    if wo:
        classification.append({"type": "word_order_error", "details": wo})

    return classification


# ----------------------------
# IRREGULARITY SCORE
# ----------------------------
def writing_irregularity_score(text, age):
    errors = classify_errors(text)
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


# ----------------------------
# THRESHOLD CLASSIFICATION
# ----------------------------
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
        if wis <= 8: return "Normal"
        if wis <= 20: return "Mild"
        if wis <= 35: return "Moderate"
        return "High"

    return "Unknown"


# ----------------------------
# FULL PIPELINE
# ----------------------------
def analyze_text(text, age):
    wis = writing_irregularity_score(text, age)
    level = classify_irregularity_level(wis, age)

    return {
        "text": text,
        "age": age,
        "errors": classify_errors(text),
        "word_order": detect_word_order(text),
        "spacing_errors": detect_spacing(text),
        "irregularity_score": wis,
        "severity": level
    }


# ----------------------------
# RUN SAMPLE TEST
# ----------------------------
text = "the 6rown fox jumpsh over the lazy dog"
age = 10

result = analyze_text(text, age)
print(result)

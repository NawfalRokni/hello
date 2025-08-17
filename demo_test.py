# NLTK + Prover9 FOL Evaluator
# -------------------------------------------------------------
# Requirements (on your machine):
# - Python 3.9+
# - nltk==3.9.1
# - Prover9 binary installed and in PATH (e.g. `sudo apt-get install prover9` on Debian/Ubuntu)
#   On macOS: `brew install prover9`
#
# If Prover9 isn't on PATH, set the environment variable before running:
#   import os; os.environ["PROVER9"] = "/path/to/prover9"
#
# Then run this file: `python fol_evaluator.py`
# -------------------------------------------------------------

import re
from nltk.sem import logic
from nltk.sem import Expression
from nltk.inference import Prover9

# Reset NLTK variable counter (helps get stable variable naming)
logic._counter._value = 0
read_expr = Expression.fromstring
prover = Prover9(timeout=10)


def convert_to_nltk_rep(logic_formula: str) -> str:
    """Translate common math/FOL symbols to NLTK's logic syntax and do a few fixes.
    Note: This function is NOT automatically used by evaluate(); pass already-valid NLTK syntax
    (e.g., `all x.(P(x) -> Q(x))`). Use this only if your inputs contain Unicode symbols like ∀,∃,→,¬,∧,∨,⊕.
    """
    translation_map = {
        "∀": "all ",
        "∃": "exists ",
        "→": "->",
        "¬": "-",
        "∧": "&",
        "∨": "|",
        "⟷": "<->",
        "↔": "<->",
        "0": "Zero",
        "1": "One",
        "2": "Two",
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "6": "Six",
        "7": "Seven",
        "8": "Eight",
        "9": "Nine",
        ".": "Dot",
        "Ś": "S",
        "ą": "a",
        "’": "",
    }

    # Capitalise bare constants (e.g., `rose` -> `Rose`) when they appear as a standalone token
    constant_pattern = r"\b([a-z]{2,})(?!\()"
    logic_formula = re.sub(constant_pattern, lambda m: m.group(1).capitalize(), logic_formula)

    for key, value in translation_map.items():
        logic_formula = logic_formula.replace(key, value)

    # Ensure NLTK's required dot after quantified variable: `all x.` or `exists x.`
    quant_pattern = r"(all\s|exists\s)([a-z])"
    def replace_quant(match):
        return match.group(1) + match.group(2) + "."
    logic_formula = re.sub(quant_pattern, replace_quant, logic_formula)

    # Remove stray dots between adjacent variables like `x.y` -> `xy` inside scopes
    dotted_param_pattern = r"([a-z])\.(?=[a-z])"
    def replace_dotted_param(match):
        return match.group(1)
    logic_formula = re.sub(dotted_param_pattern, replace_dotted_param, logic_formula)

    # XOR patterns into (A & -B) | (-A & B)
    simple_xor_pattern = r"(\w+\([^()]*\)) ⊕ (\w+\([^()]*\))"
    def replace_simple_xor(match):
        return f"(({match.group(1)} & -{match.group(2)}) | (-{match.group(1)} & {match.group(2)}))"
    logic_formula = re.sub(simple_xor_pattern, replace_simple_xor, logic_formula)

    complex_xor_pattern = r"\((.*?)\)\) ⊕ \((.*?)\)\)"
    def replace_complex_xor(match):
        # Note: This regex is heuristic; ensure your parentheses are balanced in inputs.
        left, right = match.group(1), match.group(2)
        return f"((({left})) & -({right})) | (-({left}) & ({right})))"
    logic_formula = re.sub(complex_xor_pattern, replace_complex_xor, logic_formula)

    special_xor_pattern = r"\(\(\((.*?)\)\)\) ⊕ (\w+\([^()]*\))"
    def replace_special_xor(match):
        left, right = match.group(1), match.group(2)
        return f"((({left})) & -{right}) | (-({left}) & {right})"
    logic_formula = re.sub(special_xor_pattern, replace_special_xor, logic_formula)

    return logic_formula


def get_all_variables(text: str):
    """Return unique items appearing inside predicate parentheses: P(a,b,c) -> [a,b,c]."""
    pattern = r"\([^()]+\)"
    matches = re.findall(pattern, text)
    all_variables = []
    for m in matches:
        m = m[1:-1]
        m = m.split(",")
        all_variables += [i.strip() for i in m]
    return list(set(all_variables))


def reformat_fol(fol: str) -> str:
    """Sanitise symbols inside predicate arguments (only inside ( ... ) ).
    Replaces spaces/dots/dashes numerals, to keep NLTK parser happier with constants.
    """
    translation_map = {
        "0": "Zero",
        "1": "One",
        "2": "Two",
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "6": "Six",
        "7": "Seven",
        "8": "Eight",
        "9": "Nine",
        ".": "Dot",
        "’": "",
        "-": "_",
        "'": "",
        " ": "_",
    }
    all_variables = get_all_variables(fol)
    for variable in all_variables:
        variable_new = variable[:]
        for k, v in translation_map.items():
            variable_new = variable_new.replace(k, v)
        fol = fol.replace(variable, variable_new)
    return fol


def evaluate(premises, conclusion):
    """Return 'True' if conclusion provable from premises;
    'False' if negation provable; otherwise 'Uncertain'.

    IMPORTANT: Write quantifiers with NLTK dots: `all x.(...)`, `exists x.(...)`.
    """
    premises = [reformat_fol(p) for p in premises]
    conclusion = reformat_fol(conclusion)

    c = read_expr(conclusion)
    p_list = [read_expr(p) for p in premises]

    if prover.prove(c, p_list):
        return "True"

    neg_c = read_expr(f"-({conclusion})")
    if prover.prove(neg_c, p_list):
        return "False"

    return "Uncertain"


def evaluate_further(premises, conclusion):
    """Placeholder for advanced tactics (e.g., decomposition) — extend as needed."""
    premises = [reformat_fol(p) for p in premises]
    conclusion = reformat_fol(conclusion)
    conclusion_expr = read_expr(conclusion)
    conclusion_expr_negation = read_expr(f"-({conclusion})")
    premises_expr_list = [read_expr(p) for p in premises]
    # TODO: Add your neurosymbolic / splitting tactics here.
    return None


def fol_normal_form(expr: str) -> str:
    """Placeholder for normalisation to CNF/NNF/etc., as needed by your pipeline."""
    return expr


# --------------------------
# Runnable Examples
# --------------------------

def run_examples():
    examples = []

    # 1) TRUE example
    premises_true = [
        "all x.(Student(x) -> Human(x))",
        "all x.(Studies(x) -> Student(x))",
        "Studies(Rose)",
    ]
    conclusion_true = "Human(Rose)"
    examples.append(("TRUE", premises_true, conclusion_true))

    # 2) FALSE example (premises entail the negation of the conclusion)
    premises_false = [
        "-(Dog(Tom))",  # i.e., not Dog(Tom)
    ]
    conclusion_false = "Dog(Tom)"
    examples.append(("FALSE", premises_false, conclusion_false))

    # 3) UNCERTAIN example (neither provable nor refutable from given premises)
    premises_uncertain = [
        "Man(Socrates)",
    ]
    conclusion_uncertain = "Mortal(Socrates)"
    examples.append(("UNCERTAIN", premises_uncertain, conclusion_uncertain))

    # 4) (Optional) Unicode to NLTK conversion demo
    unicode_formula = "∀x (P(x) → Q(x))"
    print("Converted Unicode FOL -> NLTK:", convert_to_nltk_rep(unicode_formula))

    for label, prem, concl in examples:
        result = evaluate(prem, concl)
        print("\n==", label, "example ==")
        print("Premises:")
        for p in prem:
            print("  ", p)
        print("Conclusion:")
        print("  ", concl)
        print("Result:", result)


if __name__ == "__main__":
    run_examples()

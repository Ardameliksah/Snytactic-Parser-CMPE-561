import json
import spacy

from cfg_to_cnf import load_cfg_from_json, cfg_to_cnf
from tree_utils import Tree


class TokenInfo:
    def __init__(self, text, lemma, tag, morph):
        self.text = text
        self.lemma = lemma
        self.tag = tag
        self.morph = morph


class Lexicon:
    def __init__(self, lex_json):
        self.verbs = lex_json.get("verbs", {})
        self.dets = lex_json.get("determiners", {})
        self.modals = lex_json.get("modals", {})

    def verb_frames(self, lemma):
        entry = self.verbs.get(lemma)
        if entry is None:
            return None
        return entry.get("frames", [])

    def det_requires_number(self, lemma):
        return self.dets.get(lemma, {}).get("requires_noun_number")

    def modal_requires_verbform(self, lemma):
        return self.modals.get(lemma, {}).get("requires_verbform")

    def is_be_aux(self, lemma):
        return bool(self.verbs.get(lemma, {}).get("is_be", False))

    def is_do_aux(self, lemma):
        return bool(self.verbs.get(lemma, {}).get("is_doaux", False))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_spacy():
    return spacy.load("en_core_web_sm")


def token_to_info(tok):
    return TokenInfo(
        text=tok.text,
        lemma=tok.lemma_.lower(),
        tag=tok.tag_,
        morph=tok.morph.to_dict(),
    )


def preprocess(nlp, sent):
    doc = nlp(sent)
    toks = []
    for t in doc:
        if t.is_space or t.is_punct:
            continue
        toks.append(token_to_info(t))
    return toks


def print_spacy_analysis(toks):
    print("spaCy preprocessing output (this is why lexicon can stay small):")
    for t in toks:
        print(f"  text={t.text:<12} lemma={t.lemma:<12} tag={t.tag:<5} morph={t.morph}")


def get_number(morph):
    return morph.get("Number")


def get_person(morph):
    return morph.get("Person")


def get_tense(morph):
    return morph.get("Tense")


def is_neg(tok):
    return tok.lemma == "not" or tok.morph.get("Polarity") == "Neg"


class CKYCNFParser:
    def __init__(self, cnf, lex):
        self.cnf = cnf
        self.lex = lex

    def get_parents(self, terminal_tag):
        return self.cnf.terminal_parents.get(terminal_tag, set())

    def is_np_like(self, cat):
        return cat in {"NP", "PRED"}

    def is_nbar_like(self, cat):
        return cat == "NBAR"

    def is_v_like(self, cat):
        return cat == "V"

    def is_pp_like(self, cat):
        return cat in {"PP", "PPSEQ"}

    def is_vp_like(self, cat):
        return cat in {"VP", "VPBASE"}

    def seed_categories(self, tok):
        base = {tok.tag}
        if is_neg(tok):
            base.add("NEG")

        out = set()
        for b in base:
            out |= self.get_parents(b)
        return out

    def parse(self, toks, return_tree=False, start_symbols=("SDECL", "SYNQ", "SWHQ", "SIMP")):
        n = len(toks)
        chart = [[{} for _ in range(n)] for _ in range(n)]
        back = [[{} for _ in range(n)] for _ in range(n)]

        for i, tok in enumerate(toks):
            feats = self._init_feats(tok)

            for cat in self.seed_categories(tok):
                chart[i][i][cat] = feats.copy()
                back[i][i][cat] = None

            if self.lex.is_be_aux(tok.lemma) and tok.tag in {"VBP", "VBD", "VBZ"}:
                chart[i][i]["BE"] = feats.copy()
                back[i][i]["BE"] = None

            if self.lex.is_do_aux(tok.lemma) and tok.tag in {"VB", "VBP", "VBD", "VBZ"}:
                chart[i][i]["DOAUX"] = feats.copy()
                back[i][i]["DOAUX"] = None

        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span - 1
                for k in range(i, j):
                    left_cell = chart[i][k]
                    right_cell = chart[k + 1][j]

                    for B, f_left in left_cell.items():
                        for C, f_right in right_cell.items():
                            parents = self.cnf.binary_parents.get((B, C), [])
                            for A in parents:
                                if not self._binary_ok(A, B, C, f_left, f_right):
                                    continue

                                feats = self._compose_feats(A, f_left, f_right)
                                if A not in chart[i][j]:
                                    chart[i][j][A] = feats
                                    back[i][j][A] = (k, B, C)

        ok = any(s in chart[0][n - 1] for s in start_symbols)

        if not return_tree:
            return ok

        if not ok:
            return False, None

        root = None
        for s in start_symbols:
            if s in chart[0][n - 1]:
                root = s
                break

        tree = self._build_tree(toks, back, 0, n - 1, root)
        return True, tree

    def _build_tree(self, toks, back, i, j, sym):
        bp = back[i][j].get(sym)

        if bp is None:
            tok = toks[i]
            chain = self.cnf.unary_chain_map.get((tok.tag, sym))

            if chain and len(chain) > 1:
                leaf = Tree(tok.tag, [], f"{tok.text}/{tok.tag}")
                curr = leaf
                for idx in range(len(chain) - 2, -1, -1):
                    curr = Tree(chain[idx], [curr])
                return curr

            return Tree(sym, [], f"{tok.text}/{tok.tag}")

        k, B, C = bp
        left = self._build_tree(toks, back, i, k, B)
        right = self._build_tree(toks, back, k + 1, j, C)
        return Tree(sym, [left, right])

    def _init_feats(self, tok):
        f = {}

        if tok.tag in {"DT", "PRP$"}:
            f["det_lemma"] = tok.lemma

        if tok.tag in {"NN", "NNS", "NNP", "NNPS"}:
            num = get_number(tok.morph) or "Sing"
            f["noun_number"] = num
            f["subj_number"] = num
            f["subj_person"] = "3"

        if tok.tag == "PRP":
            f["subj_number"] = get_number(tok.morph)
            f["subj_person"] = get_person(tok.morph)

        if tok.tag in {"VB", "VBD", "VBP", "VBZ"}:
            f["verb_lemma"] = tok.lemma
            f["verb_frames"] = self.lex.verb_frames(tok.lemma)
            f["head_verb_tag"] = tok.tag
            f["head_verb_tense"] = get_tense(tok.morph)
            f["has_base_verb"] = (tok.tag == "VB")

        if tok.tag in {"IN", "TO"}:
            f["prep_lemma"] = tok.lemma

        if tok.tag == "MD":
            f["modal_lemma"] = tok.lemma

        return f

    def _binary_ok(self, A, B, C, f_left, f_right):
        if "det_lemma" in f_left and "noun_number" in f_right:
            req = self.lex.det_requires_number(f_left.get("det_lemma"))
            if req is not None and f_right.get("noun_number") != req:
                return False

        if "det_lemma" in f_right and "noun_number" in f_left:
            req = self.lex.det_requires_number(f_right.get("det_lemma"))
            if req is not None and f_left.get("noun_number") != req:
                return False

        if self.is_vp_like(A) and self.is_v_like(B) and self.is_np_like(C):
            frames = f_left.get("verb_frames") or []
            return any(x.startswith("NP") for x in frames)

        if self.is_vp_like(A) and self.is_v_like(B) and self.is_pp_like(C):
            frames = f_left.get("verb_frames") or []
            allowed = {x.split(":")[1] for x in frames if x.startswith("PP:")}
            return (not allowed) or (f_right.get("prep_lemma") in allowed)

        if self.is_vp_like(A) and self.is_vp_like(B) and self.is_pp_like(C):
            frames = f_left.get("verb_frames") or []
            allowed = {x.split(":")[1] for x in frames if "PP:" in x}
            return (not allowed) or (f_right.get("prep_lemma") in allowed)

        if self.is_vp_like(A) and self.is_vp_like(B) and self.is_np_like(C):
            frames = f_left.get("verb_frames")
            if frames is None:
                return True
            frames = frames or []
            return any(x.startswith("NP") for x in frames)

        if A == "SDECL" and self.is_np_like(B) and C == "VP":
            subj_n = f_left.get("subj_number")
            subj_p = f_left.get("subj_person")
            tag = f_right.get("head_verb_tag")
            tense = f_right.get("head_verb_tense")

            if tense == "Past" or tag == "VBD":
                return True
            if tag == "VBZ":
                return subj_n == "Sing" and subj_p == "3"
            if tag == "VBP":
                return not (subj_n == "Sing" and subj_p == "3")
            return True

        if A == "SYNQ" and B == "MODAL":
            return bool(f_right.get("has_base_verb", False))

        if A == "SIMP" and B == "DO_NEG":
            return bool(f_right.get("has_base_verb", False))

        return True

    def _compose_feats(self, A, f_left, f_right):
        out = {}

        if self.is_np_like(A):
            for k in ("noun_number", "subj_number", "subj_person", "det_lemma"):
                if k in f_left and f_left[k] is not None:
                    out[k] = f_left[k]
                if k in f_right and f_right[k] is not None:
                    out[k] = f_right[k]

        if self.is_nbar_like(A):
            for k in ("noun_number", "subj_number", "subj_person"):
                if k in f_right and f_right[k] is not None:
                    out[k] = f_right[k]
                elif k in f_left and f_left[k] is not None:
                    out[k] = f_left[k]

        if A in {"VP", "VPBASE", "QTAIL", "SIMP"}:
            out["verb_lemma"] = f_left.get("verb_lemma") or f_right.get("verb_lemma")

            frames = f_left.get("verb_frames")
            if frames is None:
                frames = f_right.get("verb_frames")
            out["verb_frames"] = frames

            out["head_verb_tag"] = f_left.get("head_verb_tag") or f_right.get("head_verb_tag")
            out["head_verb_tense"] = f_left.get("head_verb_tense") or f_right.get("head_verb_tense")
            out["has_base_verb"] = bool(f_left.get("has_base_verb")) or bool(f_right.get("has_base_verb"))

        if self.is_pp_like(A):
            out["prep_lemma"] = f_left.get("prep_lemma") or f_right.get("prep_lemma")

        return out


def build_system(grammar_path, lexicon_path):
    cfg = load_cfg_from_json(grammar_path)
    cnf = cfg_to_cnf(cfg)
    lex = Lexicon(load_json(lexicon_path))
    return CKYCNFParser(cnf, lex)

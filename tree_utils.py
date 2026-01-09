from typing import Optional, List


class Tree:
    def __init__(self, label, children, token=None):
        self.label = label
        self.children = children
        self.token = token

    def is_leaf(self):
        return self.token is not None


def bracketed(t):
    if t.is_leaf():
        return f"({t.label} {t.token})"
    return f"({t.label} {' '.join(bracketed(c) for c in t.children)})"


def project_to_cfg(t):
    def proj(node):
        if node.is_leaf():
            return [node]

        kids = []
        for c in node.children:
            kids.extend(proj(c))

        if node.label in {"NBAR_CONJTAIL", "PPSEQ"}:
            return kids

        if "_BIN" in node.label:
            return kids

        return [Tree(label=node.label, children=kids)]

    out = proj(t)
    if len(out) == 1:
        return out[0]
    return Tree(label="ROOT", children=out)

import json


class CFGGrammar:
    def __init__(self, unary_rules, binary_rules, raw, terminals):
        self.unary_rules = unary_rules
        self.binary_rules = binary_rules
        self.raw = raw
        self.terminals = terminals


class CNFGrammar:
    def __init__(self, binary_parents, terminal_parents, unary_chain_map, cfg):
        self.binary_parents = binary_parents
        self.terminal_parents = terminal_parents
        self.unary_chain_map = unary_chain_map
        self.cfg = cfg


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cfg_from_json(path):
    raw = load_json(path)
    prods = raw.get("CFGOurRules", [])

    nonterms = set()
    rules = []
    for item in prods:
        if not item or len(item) != 2:
            continue
        lhs = item[0]
        rhs = item[1]
        if not isinstance(rhs, list):
            continue
        nonterms.add(lhs)
        rules.append((lhs, rhs))

    terminals = set()
    for lhs, rhs in rules:
        for sym in rhs:
            if sym not in nonterms:
                terminals.add(sym)

    unary_rules = []
    binary_rules = []

    counter = {}

    def helper_name(A):
        k = counter.get(A, 0) + 1
        counter[A] = k
        return A + "_BIN" + str(k)

    for A, rhs in rules:
        if len(rhs) == 1:
            unary_rules.append((A, rhs[0]))
        elif len(rhs) == 2:
            binary_rules.append((A, rhs[0], rhs[1]))
        elif len(rhs) > 2:
            prev = A
            for i in range(len(rhs) - 2):
                B = rhs[i]
                H = helper_name(A)
                binary_rules.append((prev, B, H))
                prev = H
            binary_rules.append((prev, rhs[-2], rhs[-1]))

    return CFGGrammar(unary_rules, binary_rules, raw, terminals)


def compute_unary_closure(unary_rules):
    parents_of = {}
    symbols = set()

    for parent, child in unary_rules:
        parents_of.setdefault(child, set()).add(parent)
        symbols.add(parent)
        symbols.add(child)

    closure = {}
    for s in symbols:
        closure[s] = set([s])

    chain_map = {}

    for s in list(symbols):
        agenda = [(s, [s])]
        visited = set([s])

        while agenda:
            x, path = agenda.pop()
            for p in parents_of.get(x, set()):
                closure[s].add(p)
                if p not in visited:
                    visited.add(p)
                    new_path = path + [p]
                    agenda.append((p, new_path))
                    chain_map[(s, p)] = new_path

    return closure, chain_map


def cfg_to_cnf(cfg):
    closure, chain_map = compute_unary_closure(cfg.unary_rules)

    binary_parents = {}
    terminal_parents = {}

    for A, B, C in cfg.binary_rules:
        A_parents = closure.get(A, set([A]))
        B_parents = closure.get(B, set([B]))
        C_parents = closure.get(C, set([C]))

        for Ap in A_parents:
            for Bp in B_parents:
                for Cp in C_parents:
                    key = (Bp, Cp)
                    binary_parents.setdefault(key, set()).add(Ap)

    for parent, child in cfg.unary_rules:
        if child in cfg.terminals:
            all_parents = closure.get(child, set([child]))
            terminal_parents.setdefault(child, set())
            for p in all_parents:
                terminal_parents[child].add(p)

    return CNFGrammar(binary_parents, terminal_parents, chain_map, cfg)

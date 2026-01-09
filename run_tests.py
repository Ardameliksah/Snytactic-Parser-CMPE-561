from parser_cnf import build_system, load_spacy, preprocess, print_spacy_analysis
from tree_utils import bracketed, project_to_cfg

GOOD = [
    "I bought a present for my friend yesterday.",
    "I enjoy historical novels.",
    "I helped my mother with dinner yesterday.",
    "Epics tell about our national culture and history.",
    "Watermelon is the most beautiful fruit of summer.",
    "Will you attend the meeting tonight?",
    "We watched the moonlight under this tree every night.",
    "When did you come here lastly?",
    "The school was quite far from our village.",
    "Do not listen to loud music."
]

BAD = [
    "I buys a gift for my friend.",
    "I read a historical novels.",
    "I will help my father yesterday.",
    "I went the school.",
    "I was read the book.",
    "I went in the school."
]


def main():
    parser = build_system("grammar.json", "lexicon.json")
    nlp = load_spacy()

    demo_sent ="I bought a present for my friend yesterday."
    demo_toks =preprocess(nlp, demo_sent)
    print_spacy_analysis(demo_toks)

    def test_set(name, sents):
        ok = 0
        for s in sents:
            toks = preprocess(nlp, s)
            parsed, tree = parser.parse(toks, return_tree=True)
            print(f"{name},{parsed},{s}")
            if parsed and tree is not None:
                cfg_tree = project_to_cfg(tree)
                print("tree CNF :", bracketed(tree))
                print("tree CFG: ", bracketed(cfg_tree))
            ok += int(parsed)
        return ok

    good_ok = test_set("GOOD", GOOD)
    bad_ok = test_set("BAD", BAD)

    print(f"good accuracy: {good_ok}/{len(GOOD)}")
    print(f"bad rejected: {(len(BAD) - bad_ok)}/{len(BAD)}")
    print(f"overall (Good success only): {good_ok/len(GOOD)}")


if __name__ == "__main__":
    main()

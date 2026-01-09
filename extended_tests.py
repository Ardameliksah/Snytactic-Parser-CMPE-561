from parser_cnf import build_system, load_spacy, preprocess


TEST_CASES = [
    ("PARSE",  "I bought a present for my friend yesterday."),
    ("PARSE",  "I enjoy historical novels."),
    ("PARSE",  "I helped my mother with dinner yesterday."),
    ("PARSE",  "Epics tell about our national culture and history."),
    ("PARSE",  "Watermelon is the most beautiful fruit of summer."),
    ("PARSE",  "Will you attend the meeting tonight?"),
    ("PARSE",  "We watched the moonlight under this tree every night."),
    ("PARSE",  "When did you come here lastly?"),
    ("PARSE",  "The school was quite far from our village."),
    ("PARSE",  "Do not listen to loud music."),

    ("REJECT", "I buys a gift for my friend."),
    ("REJECT", "I read a historical novels."),
    ("REJECT", "I will help my father yesterday."),
    ("REJECT", "I went the school."),
    ("REJECT", "I was read the book."),
    ("REJECT", "I went in the school."),

    ("PARSE",  "The cat sleeps."),
    ("PARSE",  "I see the house."),
    ("PARSE",  "She walks to school."),
    ("PARSE",  "They eat dinner."),
    ("PARSE",  "I sleep."),
    ("PARSE",  "We work."),
    ("PARSE",  "They come."),
    ("PARSE",  "Students learn quickly."),
    ("PARSE",  "Water freezes."),
    ("PARSE",  "This book is better than that book."),
    ("PARSE",  "She is the smartest student."),
    ("PARSE",  "I saw a big red car."),
    ("PARSE",  "She quickly ran."),
    ("PARSE",  "He very carefully opened the door."),
    ("PARSE",  "I saw the man with the telescope."),

    ("REJECT", "They sleeps."),
    ("REJECT", "He sleep."),
    ("REJECT", "She are happy."),

    ("PARSE",  "I need help."),
    ("PARSE",  "She wants a book."),
    ("PARSE",  "We plan the trip."),
    ("PARSE",  "He gave a gift to Mary."),
    ("PARSE",  "The dog runs quickly."),
    ("PARSE",  "They live in the city.")
]


def main():
    parser = build_system("grammar.json", "lexicon.json")
    nlp = load_spacy()

    good_total = 0
    bad_total = 0
    good_ok = 0
    bad_ok = 0
    problems = []

    for expected, sent in TEST_CASES:
        toks = preprocess(nlp, sent)
        parsed = parser.parse(toks, return_tree=False)

        if expected == "PARSE":
            good_total += 1
            if parsed:
                good_ok += 1
            else:
                problems.append(("did not parse", sent))
        else:
            bad_total += 1
            if not parsed:
                bad_ok += 1
            else:
                problems.append(("did not reject", sent))

    print(f"parsed good: {good_ok}/{good_total}")
    print(f"rejected bad: {bad_ok}/{bad_total}")

    if problems:
        print("\nproblems:")
        for why, sent in problems:
            print(f"- {why}: {sent}")


if __name__ == "__main__":
    main()

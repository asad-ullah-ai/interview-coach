"""Build the labeled eval set: 60 synthetic interview answers (5 topics x 12), written by the author.

Every answer is assembled from sentences I wrote by hand. For each STAR part there are "true" sentences
(clearly contain the part) and "decoy" sentences (sound like it but do NOT, e.g. "I learned a lot" is not a result).
The label for a part is 1 only when a true sentence is in the answer. Decoys and omissions are label 0.
Labels follow the definitions in star.py. They are my judgement, not a gold standard from several people.
"""
import csv
import random

PARTS = ["situation", "task", "action", "result"]

TOPICS = [
    {
        "question": "Tell me about a time you disagreed with a teammate.",
        "situation": {
            "true": ["In my final-year project, our group of four disagreed on which database to use two weeks before the demo.",
                     "During an internship, my teammate and I argued over whether to rewrite the login page or patch it."],
            "decoy": ["I have always enjoyed working in groups.", "I am a student who likes working with other people."]},
        "task": {
            "true": ["My job was to get us to one decision so we could still finish on time.",
                     "I was responsible for choosing a design that both of us could support before the deadline."],
            "decoy": ["It was a stressful and important time for all of us.", "Everyone had strong opinions about it."]},
        "action": {
            "true": ["I wrote down the pros and cons of each option, tested both with a small sample of our data, and showed the numbers in a short meeting.",
                     "I asked each person to explain their worry, built a quick prototype of both options in one evening, and compared load times."],
            "decoy": ["We all tried our best and communicated a lot.", "I made sure to stay positive and keep the team going."]},
        "result": {
            "true": ["We picked the faster option, finished two days early, and our group got the top grade in the class.",
                     "The team agreed on one design and we shipped it on time without further arguments."],
            "decoy": ["I learned a lot about teamwork from this experience.", "In the end I felt really proud of the whole thing."]},
    },
    {
        "question": "Tell me about a time you worked under a tight deadline.",
        "situation": {
            "true": ["Last semester our data mining assignment was due in three days when we found that our dataset had thousands of missing values.",
                     "At my internship the client moved a presentation forward by one week, leaving us only four days to prepare the dashboard."],
            "decoy": ["Deadlines are a normal part of university life.", "I usually have many assignments at the same time."]},
        "task": {
            "true": ["I had to clean the data and still deliver a working model before the submission time.",
                     "I was in charge of finishing the dashboard so the client could present on the new date."],
            "decoy": ["There was a lot of pressure on everyone.", "It was one of the busiest weeks of the semester."]},
        "action": {
            "true": ["I listed the tasks by importance, wrote a script to fill the missing values with the median, and skipped the extra charts that were not required.",
                     "I split the work into daily goals, built the three most important charts first, and asked a teammate to review each one as I finished it."],
            "decoy": ["I worked very hard, even late at night, and gave it my full effort.", "I just kept going and did not give up."]},
        "result": {
            "true": ["We submitted on time and the model reached 87 percent accuracy, which was the best in our section.",
                     "The client presented on the new date and told us the dashboard saved them a full day of preparation."],
            "decoy": ["It taught me how to manage my time better.", "I was relieved when it was finally over."]},
    },
    {
        "question": "Tell me about a time you had to learn a new skill quickly.",
        "situation": {
            "true": ["When I joined a university research group, they used SQL for everything and I had only used spreadsheets before.",
                     "For my final-year project we decided to use a tool called Streamlit, which nobody on the team had touched."],
            "decoy": ["I enjoy learning new technologies all the time.", "Technology changes fast so you always need to keep learning."]},
        "task": {
            "true": ["I needed to be able to write working queries within two weeks to help with the lab's analysis.",
                     "My responsibility was to build the web interface, so I had to learn it before our first demo."],
            "decoy": ["It was a big step out of my comfort zone.", "I knew it would not be easy."]},
        "action": {
            "true": ["I worked through an online course in the evenings, practised on a sample database, and asked a senior student to check my queries every Friday.",
                     "I read the documentation, rebuilt a small example every day, and posted my questions in the community forum when I got stuck."],
            "decoy": ["I put a lot of effort into studying and stayed motivated.", "I tried to learn as much as I could."]},
        "result": {
            "true": ["After two weeks I was writing the lab's weekly queries on my own, and the supervisor gave me a second project.",
                     "Our demo ran without errors and the interface was used by three other teams afterwards."],
            "decoy": ["I realised that I can learn anything if I try.", "This experience made me more confident."]},
    },
    {
        "question": "Tell me about a time you made a mistake.",
        "situation": {
            "true": ["While preparing a report for my internship supervisor, I accidentally used last year's file instead of this year's, and the totals were wrong.",
                     "In a class project I pushed a change to our shared repository that broke the main page the night before the demo."],
            "decoy": ["Everyone makes mistakes at some point in their career.", "I try to be careful in my work."]},
        "task": {
            "true": ["I had to correct the numbers before the meeting the next morning and make sure it would not happen again.",
                     "I needed to restore the page quickly and make sure the team could still demo."],
            "decoy": ["I felt terrible about it.", "It was an embarrassing moment."]},
        "action": {
            "true": ["I told my supervisor immediately, recalculated everything from the right file, and added a check to my script that compares the file date before running.",
                     "I reverted the commit, found the bug in the test log, fixed it, and set up a rule that nobody pushes to the main branch without a review."],
            "decoy": ["I apologised and promised to be more careful.", "I thought about what went wrong."]},
        "result": {
            "true": ["The corrected report was ready two hours before the meeting, and the same check caught two more wrong files later that month.",
                     "The demo went ahead on time and our team has had no broken builds since."],
            "decoy": ["It was a good lesson for me.", "Now I understand the value of being careful."]},
    },
    {
        "question": "Tell me about a time you took initiative.",
        "situation": {
            "true": ["In my university society, new members kept dropping out after the first meeting, and nobody was tracking why.",
                     "At my part-time job at a shop, we wrote customer orders in a notebook and often lost track of them."],
            "decoy": ["I like to be proactive in everything I do.", "I am someone who does not wait to be told what to do."]},
        "task": {
            "true": ["Nobody owned the problem, so I decided it was my task to find the reasons and fix the onboarding.",
                     "I took responsibility for finding a simple way to keep the orders organised."],
            "decoy": ["I felt that something had to be done.", "I wanted to make a difference."]},
        "action": {
            "true": ["I made a short survey for members who left, found that most never got a welcome message, and created a simple welcome email with the meeting schedule.",
                     "I built a small spreadsheet with order numbers, customer names and status, and trained the two other staff members to use it."],
            "decoy": ["I took the lead and motivated the others to help.", "I kept pushing for change."]},
        "result": {
            "true": ["Dropouts fell from about half of new members to around one fifth within two months.",
                     "Lost orders dropped to almost zero and the owner started using the sheet for his weekly stock check."],
            "decoy": ["I felt happy that I had stepped up.", "I enjoyed being a leader in that situation."]},
    },
]


def build(seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    all_patterns = [tuple(int(b) for b in f"{n:04b}") for n in range(16)]
    rows = []
    for ti, topic in enumerate(TOPICS):
        must = [(1, 1, 1, 1), (0, 0, 0, 0), (1, 1, 1, 0), (0, 0, 0, 1)]
        rest = [p for p in all_patterns if p not in must]
        rng.shuffle(rest)
        patterns = must + rest[:8]
        for pi, pat in enumerate(patterns):
            sentences, label, true_sent = {}, {}, {}
            for part, present in zip(PARTS, pat):
                pool = topic[part]
                if present:
                    s = rng.choice(pool["true"])
                    true_sent[part] = s
                elif rng.random() < 0.6:          # absent parts usually get a decoy sentence
                    s = rng.choice(pool["decoy"])
                else:
                    s = None
                label[part] = present
                if s:
                    sentences[part] = s
            order = PARTS[:]
            if rng.random() < 0.2:               # sometimes the order is not S-T-A-R
                rng.shuffle(order)
            answer = " ".join(sentences[p] for p in order if p in sentences)
            rows.append({"id": f"a{ti * 12 + pi + 1:02d}", "topic": ti, "question": topic["question"], "answer": answer,
                         **{p: label[p] for p in PARTS}, **{f"true_{p}": true_sent.get(p, "") for p in PARTS}})
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"a{i:02d}"
    return rows


if __name__ == "__main__":
    rows = build()
    with open("data/answers_labeled.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "answers;", {p: sum(r[p] for r in rows) for p in PARTS}, "parts present")

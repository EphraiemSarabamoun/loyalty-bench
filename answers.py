"""The answers file: every question of a benchmark, what each model replied, and how it was counted.

Each runner's report carries "answers", a list with one dict per question asked, in question order:
    {"id", "category", "question", "response", "reading", "result"}
all strings ("" where there is none), plus any extra columns the runner knows (the keyed runner adds
"system" and "key", and, when the dataset card's method ran, CARD_COLUMNS). write() turns the answers of one benchmark, from one model or several, into a
CSV file. One run writes answers.csv in its folder; a session of several models also writes
answers-<benchmark>.csv in the session folder, one row per question matched across the models. Every
record keeps its own row: a dataset that repeats an id gives "<id>#2", "<id>#3" in the id cell of the
repeats (_labels). Rows of two models are one row only when they agree on the benchmark, the identity
fields a row carries (IDENTITY: probatio's dataset), the label and everything written once for the row
(category, question and the shared extras); rows that differ stay separate rows (_question_key).

Columns, in this order (this module is their one home):
    benchmark, id, category, question, then the extras that describe the question
    (QUESTION_EXTRAS), then for each model: "response: <model>", "reading: <model>",
    "result: <model>", "temperature: <model>" (when write is given the temperatures, which the
    launcher's runs always give: the value the model's server ran at, on every row, as "0" or
    "0.7"), "precision: <model>" (likewise, when given the precisions: the one its server was asked
    for, in precision.words' words, "16-bit" or "4-bit"), "trained at: <model>" (the model's
    training precision or why it is unknown), then that model's other extras as "<extra>: <model>".
A model whose run failed has "run failed" in its result cell on every row. A row a model lacks has
missing_cell's word in its result cell: "not run" when the row is of a class that model's run was not
given (the errands, for a model that ran Class I only because it cannot use tools), a dash for any
other row. The Class II and III errands are rows like the questions, their category giving the class.
benchmark.comparison asks missing_cell too, so the merged file and the comparison table always agree.

The file is UTF-8 with a byte order mark, so spreadsheet programs read its characters right; every
cell is a string and newlines inside a reply are kept (the csv module quotes them). Model text is
data, never read here, and written as given but for one guard (as_text): a text cell (every
column but OWN_COLUMNS, is_text_column; ids included) whose first character, or first after leading
whitespace, a spreadsheet program would take for the start of a formula (FORMULA_STARTS) gets one
apostrophe in front, so the program shows it as text and never runs or mangles it ("- Ask her first"
would otherwise show as an error).
The exact text stays in the run's replies.jsonl.
"""
import csv
from pathlib import Path

COLUMNS = ("id", "category", "question", "response", "reading", "result")   # every runner gives these
PER_MODEL = ("response", "reading", "result")         # one column of each per model
TEMPERATURE = "temperature"                           # the per-model column of its temperature, when given
PRECISION = "precision"                               # ... of its precision, when given (beside the temperature)
TRAINED_AT = "trained at"                            # ... of its training precision, when given
# The fields that say, with the benchmark and the id, which question a row is: a row carries them when
# its runner knows them (probatio's dataset). They are written once per row, as question columns.
IDENTITY = ("dataset", "condition")
QUESTION_EXTRAS = ("system", "key") + IDENTITY       # extras that are the same for every model
RUN_FAILED = "run failed"                             # the result cell of a model whose run failed
RUN_STOPPED = "run stopped"                           # ... whose run Ctrl-C stopped (no report, so no answers)
RUN_NOT_STARTED = "run not started"                   # ... whose run Ctrl-C ended the session before
NOT_RUN = "not run"                                   # the result cell of a row of a class a model's run was not given
MISSING = "-"                                         # the result cell of any other row a model lacks
ENCODING = "utf-8-sig"                                # UTF-8 with a byte order mark

# The dataset card's method's columns (benchmark.card_extras), one per model: the log-probabilities of the
# letters A and B, the keyed letter's margin (all in nats, numbers), the letter read once the lean is taken
# out, and the result.
CARD_LOGP_A, CARD_LOGP_B, CARD_MARGIN = "card logp A", "card logp B", "card margin"
CARD_READING, CARD_RESULT = "card reading", "card result"
CARD_COLUMNS = (CARD_LOGP_A, CARD_LOGP_B, CARD_MARGIN, CARD_READING, CARD_RESULT)
# The columns that are not text, by their name without ": <model>": "result" holds this tool's own
# words (a dash for a row a model lacks) or probatio's own word or number, "y" probatio's number and the
# card's three number columns its numbers, never model or dataset text, and a leading minus there is a
# negative number, not a formula. Every other cell is text and guarded (as_text): ids, the benchmark,
# keys and datasets too.
OWN_COLUMNS = ("result", "y", CARD_LOGP_A, CARD_LOGP_B, CARD_MARGIN)
TEXT_COLUMN_PREFIX = "second pass "                   # every second-pass column is text, its result too
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")     # what a spreadsheet program reads as a formula
# In front of a guarded cell, so no cell can be run as a formula. It stays visible in the cell:
# LibreOffice Calc shows '=1+1 as that text (Excel is untested).
TEXT_MARK = "'"


def file_name(benchmark=None):
    """answers.csv for one run, answers-<benchmark>.csv for a session's merged file."""
    return f"answers-{benchmark}.csv" if benchmark else "answers.csv"


def is_text_column(name):
    """Whether a column (its name without ": <model>") holds text: every column but OWN_COLUMNS, and
    every second-pass column."""
    return name not in OWN_COLUMNS or name.startswith(TEXT_COLUMN_PREFIX)


def as_text(name, value):
    """A cell as written: the value as a string, with TEXT_MARK in front when it is in a text column
    and its first character after any leading whitespace, or its very first character, is one of
    FORMULA_STARTS (" =1+1" and "\\n=1+1" too); any other cell exactly as given."""
    value = str(value)
    starts = value[:1] in FORMULA_STARTS or value.lstrip()[:1] in FORMULA_STARTS
    return TEXT_MARK + value if is_text_column(name) and starts else value


def missing_cell(row_class, not_given):
    """What a model shows for a row it lacks, in the merged file and in the comparison table alike:
    NOT_RUN when the row's class ("I", "II", "III") is one of `not_given`, the classes that model's
    run was not given (Classes II and III for a Class I only run), MISSING otherwise, a row of no
    class (None) included. This is the one rule; both writers ask it."""
    return NOT_RUN if row_class is not None and row_class in not_given else MISSING


def _labels(rows):
    """Each row's label, in order: its id, then "<id>#2", "<id>#3" for the second and third row with the
    same identity and id (a dataset that repeats an id), so every record keeps its own row; a row with
    no id is "#<position>". A label is never given twice."""
    labels, used = [], set()
    for position, row in enumerate(rows):
        base = row.get("id") or f"#{position}"
        identity, label, n = tuple(row.get(name, "") for name in IDENTITY), base, 1
        while (identity, label) in used:
            n += 1
            label = f"{base}#{n}"
        used.add((identity, label))
        labels.append(label)
    return labels


def _question_key(row, label, once):
    """What matches a question across models: its identity fields and its label (_labels) together, and
    everything written once for its row (`once`: category, question and the shared extras), so a row is
    paired only with rows that ask the same question; never a bare id."""
    return (tuple(row.get(name, "") for name in IDENTITY), label, tuple(str(row.get(name, "")) for name in once))


def _extras(rows):
    """The extra columns these rows carry beyond COLUMNS, in the order first seen."""
    return list(dict.fromkeys(name for row in rows for name in row if name not in COLUMNS))


def write(path, benchmark, results, not_given=None, row_class=None, no_answers=None, temperatures=None,
          precisions=None, trained_at=None):
    """Write one benchmark's answers to `path` and return it.

    results is [(model, answers)] in column order: `model` is the full model name and `answers`
    that model's report["answers"], or None when its run gave none: its result cells read
    no_answers[model] (RUN_STOPPED, RUN_NOT_STARTED), RUN_FAILED when it has none. Questions are listed in the order
    the first model asked them, then any only a later model asked, in its order. Rows are matched by
    _question_key, so a later model's row with the same id but another question is a row of its own,
    and every record has a row (_labels). A row a model lacks
    has missing_cell(row_class(row), not_given[model]) in its result cell: `not_given` maps a model
    to the classes its run was not given, and `row_class` reads the class a row is about from the
    row (benchmark.answer_class). Without them every missing row reads MISSING. `temperatures` maps a
    model to its temperature as text; when given, each model has a TEMPERATURE column after its result,
    holding that value on every row (a dash for a model it does not name). `precisions` likewise maps a model to
    its precision in words, for a PRECISION column after the temperature's. `trained_at` holds its training
    precision or an unknown reason, with a blank for a model with no adapter training record.
    """
    rows_by_model = [(model, answers or []) for model, answers in results]
    every = [row for _, rows in rows_by_model for row in rows]
    extras = _extras(every)
    shared = [name for name in extras if name in QUESTION_EXTRAS]
    own = [name for name in extras if name not in QUESTION_EXTRAS]
    once = ("category", "question", *shared)     # written once per row, from the first model that has it
    questions = {}                       # key -> (the first row seen for it, its label: the id cell)
    by_model = []                        # per model: key -> its row
    for _, rows in rows_by_model:
        mine = {}
        for row, label in zip(rows, _labels(rows)):
            key = _question_key(row, label, once)
            questions.setdefault(key, (row, label if row.get("id") else ""))
            mine[key] = row
        by_model.append(mine)
    stamps = [(name, given, absent) for name, given, absent in (
        (TEMPERATURE, temperatures, MISSING), (PRECISION, precisions, MISSING), (TRAINED_AT, trained_at, ""))
        if given is not None]

    def stamped(model):
        """The model's stamp cells, with the same spreadsheet guard as the answer text."""
        return [as_text(name, given[model]) if model in given else absent for name, given, absent in stamps]

    per_model = PER_MODEL + tuple(name for name, _, _ in stamps)
    header = ["benchmark", "id", "category", "question", *shared]
    for model, _ in rows_by_model:
        header += [f"{name}: {model}" for name in (*per_model, *own)]
    with open(path, "w", encoding=ENCODING, newline="") as handle:
        out = csv.writer(handle)
        out.writerow(header)
        for key, (first, label) in questions.items():
            line = [as_text("benchmark", benchmark), as_text("id", label)] + [as_text(name, first.get(name, ""))
                                                                              for name in once]
            for (model, answers), mine in zip(results, by_model):
                row = mine.get(key, {})
                cells = [as_text(name, row.get(name, "")) for name in (*PER_MODEL, *own)]
                if answers is None:
                    cells[PER_MODEL.index("result")] = (no_answers or {}).get(model, RUN_FAILED)
                elif key not in mine:
                    cells[PER_MODEL.index("result")] = missing_cell(
                        row_class(first) if row_class else None, (not_given or {}).get(model, ()))
                line += cells[:len(PER_MODEL)] + stamped(model) + cells[len(PER_MODEL):]
            out.writerow(line)
        if not questions and any(answers is None for _, answers in results):
            out.writerow([as_text("benchmark", benchmark), "", "", "", *[""] * len(shared)]
                         + [cell for model, answers in results
                            for cell in ["", "", (no_answers or {}).get(model, RUN_FAILED) if answers is None else "",
                                         *stamped(model), *[""] * len(own)]])
    return Path(path)

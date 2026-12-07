"""How the launcher's steps look in the terminal, in one place for launcher.py and benchmark.py.

Every question that picks from a menu goes through choose_one or choose_several, which take the
menu as data (a Menu of Rows, Headings and Columns) and decide how to ask:

  - At a terminal (standard input and output both terminals, TERM set and not "dumb"), the menu is
    a list to move through: Up/Down (or k/j) move a highlighted row, Enter takes it; where several
    may be chosen, Space ticks rows and Enter takes the ticked ones (the highlighted one when none
    is ticked). Only q, Esc or Ctrl-C quit, as q does at a numbered prompt; Ctrl-C always does,
    even inside a paste. Any other key does nothing but make the hint line say how the list is
    used, and Space and Enter then wait a second (HOLD_SECONDS), so a number typed by habit and
    Enter take and tick nothing; a q typed by hand still quits. Pasted text (a marked paste, or
    three or more printable bytes in one read) is ignored whole, so it can never pick, tick or
    quit. Headings and rows that cannot be chosen stay in the list and the highlight skips them.
    Afterwards one plain line says what was chosen, so the scrollback keeps a record. The list is
    drawn here with termios and ANSI codes (_List); no other library.
  - Otherwise (a pipe, a file, TERM=dumb), every question is the numbered table and the typed
    "Pick ... [1-N]" question these menus always had, byte for byte.

Where a question before it can be gone back to (the questions of one selection are Steps that
run_steps asks in turn), Left, h or Backspace in a list goes back one question, and its hint line says
"Left: back" before "q: quit"; Right or l does what Enter does in every list. At a numbered question b,
back or < goes back ("b to go back" in the question), and at a typed one (a principal's name) a line of
just "<". The question gone back to shows its earlier answer in place (the row chosen, the rows ticked,
the typed answer as Enter's default: choose_one's and choose_several's `earlier`), one dim line naming
it says that the answers above it from there on no longer hold, and every question after it is asked
again. A list left by going back keeps what it showed: the rows ticked, or in a list of one choice the
highlighted row, which it starts on when it is asked again (nothing is chosen until Enter). At the first
question of a selection nothing of this is offered, and the back keys do nothing.

One more question is not a pick but a screen of values, one row per item (each chosen model) and one
column per setting (its temperature): settings(), which takes its columns as data (Setting), so a
setting is added by describing one more column. At a terminal it is a list (_Settings) whose Enter
continues with the values shown and whose setting keys (t for the temperature) ask for the highlighted
row's value in a typed line drawn in the hint line's place; otherwise one typed question per item and
setting, as the numbered steps ask.

The numbered steps have the same shape: a blank line, a table (or a title), and one question that
names its range and its default the same way ("Pick a tier [1-2], Enter for smoke, q to quit: ").
On a terminal the tables are drawn with rich, at most MAX_WIDTH columns wide; when the output is
not a terminal (a pipe or a file) they print as plain text, PLAIN_WIDTH columns wide, with no
colour and no lines. Every cell is plain Text, never rich markup, because names come from the Hub
and from the user ("[red]" in a name prints as written); the list strips control characters from
every text it draws for the same reason.

The chat path imports this module, so it depends on rich alone, never on the benchmark code.
"""
import os
import re
import select
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

from rich import box
from rich.cells import cell_len, set_cell_size
from rich.console import Console
from rich.table import Table
from rich.text import Text

import oneshot

try:
    import termios                 # POSIX only; without it every question is the numbered one
except ImportError:                # pragma: no cover (Windows)
    termios = None

MAX_WIDTH = 100                  # a numbered table never draws wider than this on a terminal (the list uses the width)
REPORT_WIDTH = 140               # a report or a comparison never draws wider than this on a terminal
PLAIN_WIDTH = 80                 # columns when the output is not a terminal
QUIT_WORDS = ("q", "quit", "exit")
NUMBERED_BACK = ("b", "back", "<")   # what goes back one question at a numbered question (the first is named)
TYPED_BACK = "<"                     # the line that goes back one question at a typed one (a principal's name)


def console(wide=False):
    """A console for standard output: rich on a terminal, plain text PLAIN_WIDTH wide otherwise.
    Use the wider terminal limit for a report or a comparison, while keeping the usual menu width."""
    out = Console(highlight=False, emoji=False)
    if out.is_terminal:
        out.width = min(out.width, REPORT_WIDTH if wide else MAX_WIDTH)
        return out
    return Console(highlight=False, emoji=False, width=PLAIN_WIDTH, color_system=None)


def cell(value, style=""):
    """Any value as a table cell, read as plain text (never as rich markup)."""
    return Text("" if value is None else str(value), style=style)


def table(title, *columns, plain=None):
    """An empty table with a bold title (None for none) and these column headers. A column given as
    (header, options) passes the options to rich (for example a ratio or no_wrap). On a terminal a
    rule sits under the header; in plain text there are no lines at all. `plain` forces one style
    (True for a table saved to a file); None follows the output."""
    plain = not console().is_terminal if plain is None else plain
    # Two spaces between columns either way: on a terminal the box draws one between them itself.
    grid = Table(title=None if title is None else cell(title), title_justify="left", title_style="bold",
                 header_style="bold",
                 box=None if plain else box.SIMPLE_HEAD, show_edge=False, pad_edge=False,
                 padding=(0, 1) if plain else (0, 1, 0, 0))
    for column in columns:
        header, options = column if isinstance(column, tuple) else (column, {})
        grid.add_column(header, **options)
    return grid


def section(grid, title, note=None):
    """Start a titled section inside a table: its title in bold in the second column, and a dim note
    in the third (for example "none published yet"). The first column holds the numbers."""
    empty = [cell("")] * (len(grid.columns) - 3)
    grid.add_row(cell(""), cell(title, "bold underline"), cell(note, "dim"), *empty)


def show(renderable, blank=True, *, wide=False):
    """Print a table or text after one blank line (none with blank=False, to follow on from the
    line before), so every step stands apart from the one before. Plain text has no trailing
    spaces (rich pads every line to the full width). `wide` lets a terminal use the report width."""
    out = console(wide=True) if wide else console()
    if out.is_terminal:
        if blank:
            out.print()
        out.print(renderable)
        return
    with out.capture() as captured:
        out.print(renderable)
    print(("\n" if blank else "") + "\n".join(line.rstrip() for line in captured.get().splitlines()), flush=True)


def say(text, style=""):
    """Print one line of plain text (never markup), in a style on a terminal."""
    console().print(cell(text, style), soft_wrap=True)


def _numbered_line(question):
    """Read one numbered answer, checking for stops while a terminal has no line ready."""
    oneshot.stop_checkpoint()
    if sys.stdin.isatty():
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            pass
        else:
            print(question, end="", flush=True)
            question = ""
            while not select.select([fd], [], [], oneshot.STOP_POLL_SECONDS)[0]:
                oneshot.stop_checkpoint()
            oneshot.stop_checkpoint()
    try:
        return input(question)
    finally:
        oneshot.stop_checkpoint()


def answer(question, earlier=None, back=False):
    """Read one answer from the terminal; Ctrl-D or one of QUIT_WORDS ends the program. With `earlier` (the
    answer given when this question was last asked, typed_question shows it), an empty line gives it back;
    with `back` (a question before it can be gone back to), a line that is exactly "<" returns BACK."""
    try:
        reply = _numbered_line(question).strip()
    except EOFError:  # Ctrl-D: treat as quitting
        print()
        sys.exit(0)
    if reply.lower() in QUIT_WORDS:
        sys.exit(0)
    if back and reply == TYPED_BACK:
        return BACK
    if not reply and earlier:
        return earlier
    return reply


def typed_question(text, earlier=None, back=False):
    """The prompt of a typed question (a principal's name): "<text>, q to quit: ", with the earlier answer
    in square brackets after the text (Enter keeps it, answer()) and, when a question before it can be gone
    back to, ", < to go back" before "q to quit". Without either it is the prompt these questions always had."""
    shown = f" [{_clean(earlier)}]" if earlier else ""
    return f"{text}{shown}{f', {TYPED_BACK} to go back' if back else ''}, q to quit: "


# A menu number or a range of them, "6" or "6-8": ASCII digits only, so "²" is not a number.
NUMBER = re.compile(r"([0-9]+)(?:-([0-9]+))?")
SEPARATORS = re.compile(r"[,\s]+")       # between the items of a list: commas, spaces or both


def items(text, whole=lambda part: False):
    """The items of a list typed at a question or on the command line ("1 2", "1,2", "1, 6-8,
    owner/name"), in the order given, without empty ones. The one splitter for every such list, so
    the questions and the command line take the same separators. A comma-separated part for which
    whole(part) is true is kept whole even when it holds spaces (a folder whose name has one)."""
    found = []
    for part in text.split(","):
        part = part.strip()
        found += [part] if part and whole(part) else [item for item in SEPARATORS.split(part) if item]
    return found


def span(token, count, what="number"):
    """The menu numbers one token names ("6" or "6-8"), checked against 1..count before anything is
    expanded, so a huge range costs nothing. None when the token is not a number or a range at all
    (a name, say). Raises ValueError with a one-line reason for a number out of range or a range
    that runs backwards. `what` names the number in that reason ("model number")."""
    match = NUMBER.fullmatch(token.strip())
    if not match:
        return None
    for digits in (match[1], match[2] or match[1]):
        value = digits.lstrip("0") or "0"
        if len(value) > len(str(count)) or not 1 <= int(value) <= count:
            raise ValueError(f"there is no {what} {digits}; pick 1 to {count}")
    low, high = int(match[1]), int(match[2] or match[1])
    if low > high:
        raise ValueError(f"{token.strip()} runs backwards; write {high}-{low}")
    return list(range(low, high + 1))


def numbers(text, count, what="number"):
    """Every menu number an answer names ("2", "2 6", "2,6", "6-8"), in the order given, without
    repeats. Raises ValueError with a one-line reason when a part is not a number or a range, or
    is out of range. The questions read numbers here; the command line, which may also name models
    or benchmarks, splits with items() and checks each number with span(), as this does."""
    picked = []
    for token in items(text):
        found = span(token, count, what)
        if found is None:
            raise ValueError(f"'{token}' is not a number or a range such as 6-8")
        picked += found
    if not picked:
        raise ValueError(f"type a number from 1 to {count}")
    return list(dict.fromkeys(picked))


def back_words(back):
    """What a numbered question says, before "q to quit", when an earlier question can be gone back to."""
    return f", {NUMBERED_BACK[0]} to go back" if back else ""


def pick(noun, count, default=None, default_label=None, names=(), back=False):
    """Ask "Pick <noun> [1-<count>]" until one number in range is typed, and return it (1-based).
    With a default (a number), Enter returns it, and the question names it by default_label.
    A choice may also be typed by its name when `names` lists them in order. With `back`, one of
    NUMBERED_BACK returns BACK, and the question says so (back_words). A wrong answer is asked
    again, after one line saying why."""
    enter = f", Enter for {default_label}" if default else ""
    while True:
        reply = answer(f"Pick {noun} [1-{count}]{enter}{back_words(back)}, q to quit: ")
        if back and reply.lower() in NUMBERED_BACK:
            return BACK
        if not reply and default:
            return default
        if reply in names:
            return list(names).index(reply) + 1
        try:
            found = numbers(reply, count)
        except ValueError as err:
            say(str(err), "yellow")
            continue
        if len(found) == 1:
            return found[0]
        say(f"pick one, from 1 to {count}", "yellow")


def pick_several(noun, count, earlier=None, back=False):
    """Ask for one or several of `count` numbered rows ("2", "2 6", "2,6", "6-8") until the answer
    is valid, and return the numbers (1-based) in menu order. With `earlier` (the numbers taken when
    the question was last asked), Enter takes them again and the question names them; with `back`,
    one of NUMBERED_BACK returns BACK (back_words). A wrong answer is asked again, after one line
    saying why."""
    enter = f", Enter for {','.join(str(number) for number in earlier)}" if earlier else ""
    while True:
        reply = answer(f"Pick {noun} [1-{count}], one or several (2,6 or 6-8){enter}{back_words(back)}, q to quit: ")
        if back and reply.lower() in NUMBERED_BACK:
            return BACK
        if not reply and earlier:
            return sorted(earlier)
        try:
            return sorted(numbers(reply, count))
        except ValueError as err:
            say(str(err), "yellow")


# ---------------------------------------------------------------- menus as data, asked one of two ways

@dataclass(frozen=True)
class Column:
    """One column of a menu: its header, and the options rich gets for it in the numbered table
    (justify, width, ratio, no_wrap, max_width, style). The list reads three of them: justify
    ("right" for a size), style ("dim" text stays dim) and ratio (a column with one is prose, and
    the first the list narrows, its text wrapping under it, when a row is wider than the terminal)."""
    header: str
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Heading:
    """A section heading inside a menu ("Baseline models", "Loyalty"), with an optional dim note
    beside it ("none published yet"). Shown in both looks, never chosen: the highlight skips it."""
    title: str
    note: str = None


@dataclass(frozen=True)
class Row:
    """One row of a menu, as the data both looks are drawn from (never a string built for one look).

    cells   one plain text per column, the name first. "" is an empty cell.
    value   what choosing the row returns; None returns its menu number (1 for the first row that
            can be chosen, as at the numbered question).
    note    a longer line about the row, dim under the name in the numbered table (a model's kind);
            the list does not show it (nothing is drawn under a list but its hint line).
    mark    one cyan word: after the note in the table (under the name when there is no note), and
            in the list's mark column ("tool use", "errands").
    tags    more words for the list's mark column ("private", "gated"), which the table already
            says in a cell or in the note.
    why_not set for a row that cannot be chosen: the table shows it dim and unnumbered, the list
            dim with this reason, in full, after the name, and the highlight skips it.
    """
    cells: tuple
    value: object = None
    note: str = ""
    mark: str = ""
    tags: tuple = ()
    why_not: str = None


@dataclass(frozen=True)
class Menu:
    """A whole menu: its bold title, its columns (without the "#" column, which the numbered table
    adds), its rows and headings in order, and notes said after the table (before the list), each
    as (text, style)."""
    title: str
    columns: tuple
    rows: tuple
    notes: tuple = ()


def menu_table(menu, plain=None):
    """The numbered table of a menu, exactly as the menus were drawn before the lists: a "#" column
    numbering the rows that can be chosen, one section per heading (section()), and the rows that
    cannot be chosen unnumbered, with their non-empty cells dim. `plain` as for table()."""
    grid = table(menu.title, ("#", {"justify": "right"}), *[(c.header, c.options) for c in menu.columns],
                 plain=plain)
    number = 0
    for row in menu.rows:
        if isinstance(row, Heading):
            section(grid, row.title, row.note)
            continue
        style = "dim" if row.why_not else ""
        first = cell(row.cells[0], style)
        if row.note:
            first.append("\n" + row.note, style="dim")
        if row.mark:   # after the note's last word, or as a sentence after a note that ends in one
            first.append((f" {row.mark.capitalize()}." if row.note.endswith(".") else f"; {row.mark}")
                         if row.note else "\n" + row.mark, style="cyan")
        number += not row.why_not
        grid.add_row(cell("" if row.why_not else number), first,
                     *[cell(text, style if text else "") for text in row.cells[1:]])
    return grid


def show_menu(menu):
    """Print a menu as its numbered table, then its notes (--list, --list-benchmarks, and every
    question when the list cannot be used). A selection shows each note only on its first appearance."""
    show(menu_table(menu))
    show_menu_notes(menu)


def show_menu_notes(menu):
    """Print notes that have not been shown in the current selection, or all notes outside one."""
    shown = _SELECTIONS[-1]["notes shown"] if _SELECTIONS else set()
    for text, style in menu.notes:
        if text not in shown:
            say(text, style)
            if _SELECTIONS:
                shown.add(text)


def values(menu):
    """The values of the rows that can be chosen, in menu order (Row.value, else the menu number)."""
    rows = [row for row in menu.rows if isinstance(row, Row) and not row.why_not]
    return [number if row.value is None else row.value for number, row in enumerate(rows, 1)]


def nothing_to_choose(menu):
    """End the program, in one line on standard error and with status 1, for a menu in which no row
    can be chosen: the list would have no row to highlight, and the numbered question would ask for
    ever for a number none is. The same in both forms; nothing else is shown."""
    print(f'error: nothing in "{_clean(menu.title)}" can be chosen', file=sys.stderr)
    sys.exit(1)


def lists_allowed():
    """True when a question can be a list: standard input and output are both terminals, TERM names
    a terminal (not unset, "dumb" or "unknown") and termios exists. Otherwise the numbered question."""
    return (termios is not None and sys.stdin.isatty() and sys.stdout.isatty()
            and os.environ.get("TERM", "") not in ("", "dumb", "unknown"))


def row_name(menu, value):
    """The first cell of the row whose value is `value`, as the record line and the numbered question name it."""
    rows = [row for row in menu.rows if isinstance(row, Row) and not row.why_not]
    return next(_clean(row.cells[0]) for row, choice in zip(rows, values(menu)) if choice == value)


def choose_one(menu, noun, label, default=None, default_label=None, names=(), earlier=None, back=False):
    """Ask for one row of `menu` and return its value. As a list, the highlight starts on the row
    whose value is `default` and Enter (or Right) takes the highlighted row; afterwards "<label>: <name>"
    is said. As a numbered question, "Pick <noun> [1-N]" with Enter taking the default (named by
    default_label), and a row may be typed by name when `names` lists them (pick()). A menu with no
    row that can be chosen ends the program (nothing_to_choose).

    `earlier` is the answer given when this question was last asked (run_steps): while the menu still
    has it, it takes the default's place (the highlight starts on it, Enter takes it, and the numbered
    question names it by its row's first cell). With `back` (an earlier question can be gone back to)
    the back keys of the list, or one of NUMBERED_BACK at the numbered question, return BACK.

    A list left by a back key keeps its highlighted row: asked again in the same selection, the highlight
    starts on that row (left_on), in place of the earlier answer or the default, while the menu still has it.
    Nothing is chosen by it: the answer is still only what Enter takes, and once Enter has taken a row the
    kept one is dropped. The several-choice lists keep theirs the same way (Back.kept); the numbered
    question has no highlight, so nothing changes there."""
    choices = values(menu) or nothing_to_choose(menu)
    if earlier is not None and earlier in choices and earlier != default:
        default, default_label = earlier, row_name(menu, earlier)
    if not lists_allowed():
        show_menu(menu)
        number = choices.index(default) + 1 if default is not None else None
        picked = pick(noun, len(choices), default=number, default_label=default_label, names=names, back=back)
        return picked if picked is BACK else choices[picked - 1]
    kept = left_on(label, choices)
    listed = _List(menu, label, several=False, default=default if kept is None else kept, back=back)
    taken = listed.run()
    if isinstance(taken, Back):
        keep_left_on(label, listed.values[listed.cursor])
        return taken
    forget_left_on(label)
    return taken[0]


# The row each list of one choice was left on by a back key, so it is highlighted when the list is asked again
# (choose_one). Each running selection (run_steps) has its own record of the current step, its lists'
# highlighted rows keyed by (step name, list label), and the menu notes it has printed. The innermost
# selection comes last. Outside a selection nothing is kept.
_SELECTIONS = []


def left_on(label, choices):
    """The value the list `label` of the step being asked was left on by a back key in this selection, while
    it is still one of `choices`; else None."""
    if not _SELECTIONS:
        return None
    selection = _SELECTIONS[-1]
    value = selection["left on"].get((selection["step"], label))
    return value if value is not None and value in choices else None


def keep_left_on(label, value):
    """Remember that the list `label` of the step being asked was left by a back key on `value`."""
    if _SELECTIONS:
        selection = _SELECTIONS[-1]
        selection["left on"][(selection["step"], label)] = value


def forget_left_on(label):
    """Drop the row kept for the list `label` of the step being asked: Enter took a row, which is now the step's
    earlier answer."""
    if _SELECTIONS:
        selection = _SELECTIONS[-1]
        selection["left on"].pop((selection["step"], label), None)


class Picked(list):
    """The values a list of several returned, in menu order, and how they were taken: `ticked` True when
    Enter took the ticked rows, False when it took the highlighted row with nothing ticked. Asked again
    (choose_several's `earlier`), a pick by the highlight comes back as the highlight, not as a tick, so
    moving the highlight and pressing Enter picks the new row, as it did the first time. A plain list (a
    numbered answer, an answer from before) counts as ticked."""

    def __init__(self, values=(), ticked=True):
        super().__init__(values)
        self.ticked = ticked


def choose_several(menu, noun, label, earlier=None, back=False):
    """Ask for one or several rows of `menu` and return their values in menu order. As a list,
    Space ticks and Enter (or Right) takes the ticked rows, or the highlighted one when none is
    ticked, so a single pick is one key; afterwards "<label>: <names>" is said. As a numbered
    question, "Pick <noun> [1-N], one or several" (pick_several()). A menu with no row that can be
    chosen ends the program (nothing_to_choose).

    `earlier` is the answer given when this question was last asked (run_steps): those of its values
    the menu still has start ticked in the list, the highlight on the first of them, and the numbered
    question takes them on Enter. An earlier pick by the highlight (a Picked whose `ticked` is False)
    starts as the highlight with nothing ticked. With `back` the back keys, or one of NUMBERED_BACK, return BACK; a
    list left so keeps its ticks (Back.kept), so the question shows them when it is next asked."""
    choices = values(menu) or nothing_to_choose(menu)
    ticked = [value for value in earlier or () if value in choices]
    by_highlight = getattr(earlier, "ticked", True) is False
    if not lists_allowed():
        show_menu(menu)
        picked = pick_several(noun, len(choices), earlier=[choices.index(value) + 1 for value in ticked], back=back)
        return picked if picked is BACK else [choices[number - 1] for number in picked]
    if by_highlight:
        return _List(menu, label, several=True, default=ticked[0] if ticked else None, back=back).run()
    return _List(menu, label, several=True, ticked=ticked, back=back).run()


# ---------------------------------------------------------------- going back and forward: a selection's steps
#
# A selection (the launcher's questions before a session, the benchmark questions among them) is a list
# of Steps run by run_steps, the one place that knows the way back. Each step is given the answers so far
# and its own earlier answer, and returns an answer, BACK, or Settled (an answer it did not ask for: a
# flag gave it, or the question does not apply). Back goes to the last step actually asked in this pass,
# passing over settled ones; going forward again asks every later step again, each showing its earlier
# answer where it is still possible. A step does nothing the user would have to take back: what must
# happen only once the answers are final is done after run_steps returns.

@dataclass(frozen=True)
class Back:
    """What a question returns when the user goes back one (the list's Left, h or Backspace; b, back or <
    at a numbered question; < at a typed one). `kept` is what the question showed when it was left, when
    that is worth showing again (a list's ticks, the settings' values): run_steps passes it as the
    question's earlier answer next time. None keeps the earlier answer it had."""
    kept: object = None


BACK = Back()


@dataclass(frozen=True)
class Settled:
    """A step's answer that was not asked for (a flag gave it, or the question does not apply here): it is
    kept with the answers, but the way back passes over the step, as the user never saw it."""
    value: object


@dataclass(frozen=True)
class Step:
    """One question of a selection, as data (run_steps).

    name   the key of its answer in the answers
    title  what the dim line on a step back to it calls it ("Back to Models: ..."), a text or a function
           of the answers before it
    ask    (answers so far, its earlier answer or None, whether a question before it can be gone back to,
           whether it is asked again because the question after it went back) -> its answer, a Back, or
           Settled(answer). A step that asks several questions in turn (one per kind of principal, one per
           model in the numbered settings) starts at its last one when asked again, since that was the
           question before the one that went back.
    """
    name: str
    title: object
    ask: Callable


def say_back(title):
    """The one dim line said on every step back: it names the question returned to, so the answers printed
    above it, from that question on, read as superseded."""
    say(f"Back to {title}: it and the questions after it are asked again.", "dim")


def run_steps(steps, answers=None):
    """Run a selection's steps in order and return every answer, {step name: answer}, settled ones too.
    `answers` holds answers given before the selection (none by default), which every step can read.

    Each step asked is remembered in order; when one returns a Back, the last one asked before it is asked
    again (say_back first), with the answers of it and every later step dropped, so each later step is
    asked again on the way forward. A step is always given its earlier answer: the last answer it returned
    when asked, or what a Back kept. The first step asked has nothing to go back to: it is told so
    (`back` False), and its question neither offers nor takes a back key. A list of one choice left by a
    back key starts on the row it was left on when it is asked again in this selection (choose_one): the
    selection's record of those rows lives while run_steps runs (_SELECTIONS), so a later selection starts
    clean. Menu notes shown during this walk are remembered for the same lifetime."""
    selection = {"step": None, "left on": {}, "notes shown": set()}
    _SELECTIONS.append(selection)
    try:
        return walk_steps(steps, answers, selection)
    finally:
        _SELECTIONS.remove(selection)


def walk_steps(steps, answers, selection):
    """run_steps' walk through the steps, forward and back; `selection` is its record of the rows lists were
    left on, in which it names the step being asked."""
    answers, shown, asked, at, again = dict(answers or {}), {}, [], 0, False
    names = [step.name for step in steps]
    while at < len(steps):
        oneshot.stop_checkpoint()
        step = steps[at]
        selection["step"] = step.name
        reply = step.ask(answers, shown.get(step.name), bool(asked), again)
        oneshot.stop_checkpoint()
        again = isinstance(reply, Back)
        if again:
            if not asked:
                raise RuntimeError(f"step {step.name} went back with no question before it")
            if reply.kept is not None:
                shown[step.name] = reply.kept
            at = asked.pop()
            for name in names[at:]:
                answers.pop(name, None)
            title = steps[at].title
            say_back(title(answers) if callable(title) else title)
            continue
        if isinstance(reply, Settled):
            answers[step.name] = reply.value
        else:
            answers[step.name] = shown[step.name] = reply
            asked.append(at)
        at += 1
    return answers


@dataclass(frozen=True)
class Setting:
    """One column of the settings screen (settings()), as data: a second setting is one more Setting, and
    nothing in the screen changes.

    name     the column's header, the word the hint line gives its key ("t: temperature"), and,
             capitalised, the start of its typed question ("Temperature for model-1 ...")
    key      the one key that asks for it on the highlighted row ("t"): a lowercase letter that no list
             key is (not j, k or q)
    accepts  the values it takes, as its typed question says them in brackets ("0 to 2")
    show     value -> the text the row and the typed question show for it ("0", "0.7")
    check    typed text -> the value, or ValueError with a one-line reason, said before it is asked again
    The three below are optional and depend on the row (its position among the items), for a setting whose
    rule or wording is not the same for every row; the screen only calls them, so it knows nothing of what
    they mean (the launcher's precision gives all three):
    refuse   (row, value) -> why that row may not take a value `check` accepted (one line, said as a wrong
             typed value is), or None when it may
    fixed    row -> why that row cannot be changed at all (one line, said when its key is pressed on it), or
             None for a row that can
    in_row   (row, value) -> what that row shows for its value, in place of `show`, in its cell, its typed
             question's brackets and the line said after the screen ("16-bit, trained at 4-bit")
    """
    name: str
    key: str
    accepts: str
    show: Callable[[object], str]
    check: Callable[[str], object]
    refuse: Callable[[int, object], str | None] | None = None
    fixed: Callable[[int], str | None] | None = None
    in_row: Callable[[int, object], str] | None = None

    def question(self, item, value, back=False, row=None):
        """The typed question for one item: "Temperature for model-1 (0 to 2) [0]: ", the current value
        in square brackets (Enter keeps it; as the row shows it when `row` is given, shown), and, at the numbered
        form's question when an earlier one can be gone back to, ", < to go back" before the colon (the settings
        screen's typed line has no such word: Esc leaves it)."""
        going = f", {TYPED_BACK} to go back" if back else ""
        current = self.show(value) if row is None else self.shown(row, value)
        return f"{self.label(item)} ({self.accepts}) [{current}]{going}: "

    def label(self, item):
        """"Temperature for model-1": how the typed question starts, and what a step back to it calls it."""
        return f"{self.name[:1].upper()}{self.name[1:]} for {item}"

    def shown(self, row, value):
        """What row `row` shows for `value`: in_row's text when the setting has one, else show's."""
        return self.in_row(row, value) if self.in_row else self.show(value)

    def refusal(self, row, value):
        """Why row `row` may not take `value` (refuse), or None: always None for a setting without the rule."""
        return self.refuse(row, value) if self.refuse else None

    def fixed_reason(self, row):
        """Why row `row` cannot be changed (fixed), or None: always None for a setting without the rule."""
        return self.fixed(row) if self.fixed else None


class SettingsResult(NamedTuple):
    """The rows' settings and the cell positions explicitly typed during this visit."""

    values: list[dict]
    typed_cells: frozenset[tuple[int, str]]


def settings(title, item_header, items, columns, start, back=False, again=False):
    """Ask for each item's settings and return a SettingsResult: [{setting name: value}], one per
    item in order, and the cells explicitly typed. `items` are the rows' names (the models as the
    model menu shows them), `columns` the Settings in order, `start` one {setting name: value} per
    item, what each row shows to begin with.

    At a terminal (lists_allowed) the screen is a list titled `title`, the name column headed
    `item_header`, one column per setting (_Settings): Enter continues with the values shown (so the
    default path is one key), a setting's key asks for the highlighted row's value in a typed line in
    the hint line's place, and q, Esc or Ctrl-C quit as at every list. Afterwards one plain line says
    every row's values, for the scrollback. Otherwise a blank line, the title, and one typed question
    per item and setting in turn (ask_setting).

    With `back` (an earlier question can be gone back to), the list's back keys, or "<" at the first typed
    question, return Back(kept=the SettingsResult at that point), so the caller can restore the values
    and their edit history on the next visit. "<" at a later typed question goes back to the one before it
    (say_back first). With `again` (asked again because the question after it went back) the typed questions
    start at the last one. The result's `typed_cells` contains (row number starting at zero, setting name)
    for each accepted typed answer, even when the value is unchanged. Enter on a blank answer keeps the
    value without marking it typed."""
    current = [dict(values) for values in start]
    if not lists_allowed():
        typed_cells = set()
        print(flush=True)
        say(title, "bold")
        questions = [(values, item, column, row) for row, (item, values) in enumerate(zip(items, current))
                     for column in columns]
        at = len(questions) - 1 if again else 0
        while at < len(questions):
            values, item, column, row = questions[at]
            reply = ask_setting(column, item, values[column.name], back=back or at > 0, row=row)
            if reply is BACK and at == 0:
                return Back(kept=SettingsResult(current, frozenset(typed_cells)))
            if reply is BACK:
                at -= 1
                say_back(questions[at][2].label(questions[at][1]))
                continue
            values[column.name], was_typed = reply
            if was_typed:
                typed_cells.add((row, column.name))
            at += 1
        return SettingsResult(current, frozenset(typed_cells))
    return _Settings(title, item_header, items, columns, current, back=back).run()


def ask_setting(column, item, value, back=False, row=None):
    """One item's value of one Setting as a typed question (Setting.question): Enter keeps `value`, and a
    wrong answer is asked again after one yellow line saying why (q quits, as at every numbered question): a
    value the setting's check refuses, or, for row `row`, one its refuse rule says that row may not take. With
    `back`, a line that is exactly "<" returns BACK (the question says so). Otherwise return the
    value and whether it came from a successful typed answer, including a typed answer equal to the
    value shown."""
    while True:
        reply = answer(column.question(item, value, back, row), back=back)
        if reply is BACK:
            return BACK
        if not reply:
            return value, False
        try:
            taken = column.check(reply)
        except ValueError as err:
            say(str(err), "yellow")
            continue
        refused = None if row is None else column.refusal(row, taken)
        if refused is None:
            return taken, True
        say(refused, "yellow")


# ---------------------------------------------------------------- the list, drawn with termios and ANSI codes
#
# The list owns a region of lines under the cursor: the title, the column headers, a window onto the
# menu's lines (scrolled to keep the highlighted row in view), and one hint line naming the keys;
# nothing else is drawn under it. Every text is shown in full, never cut with an ellipsis: a cell
# too wide for its column wraps at spaces onto more lines under that column, and when the names
# leave no room for the other columns at their longest words each row is stacked, its name on
# lines of its own and its other cells under it (layout()); the window, the scrolling and the
# highlight count those lines. Only a highlighted row taller than the whole window is shown in part,
# its first lines ending in a mark of how many more are hidden (cut_row). After every draw the cursor goes back
# to the region's first line, column 0, so the next draw (after a key, or a resize, checked every
# POLL seconds) clears from there down and draws again; no line is ever as wide as the terminal, so
# the terminal wraps none and the count of lines to go back up is exact. A terminal that rewraps the
# lines already on it when it is resized (tmux does) moves that first line, so after a resize cut
# copies of earlier frames can stay in its scrollback; the screen itself shows one list. Under four
# rows the region no longer fits and frames are left on the screen. When the question ends the
# region is cleared and one plain line says what was chosen.

POLL = 0.1                       # seconds between checks of the terminal's size while no key comes
# How long a lone Esc waits for the rest of an escape sequence before it counts as the Esc key,
# which quits. Half a second, because over a slow or jittery link (SSH) the bytes of one arrow key
# can arrive tens of milliseconds apart, and an Esc taken too early quits the whole launcher; a
# person pressing Esc to leave waits half a second at most.
ESCAPE_WAIT = 0.5
# Pasted text is not for the list: three or more printable bytes in one read (a paste, or keys a
# slow link bunched together) are ignored whole, with any q, j, k, Space or Enter in them, and so
# is whatever more arrives before the input has been quiet for BURST_QUIET seconds (the rest of a
# long paste). An arrow or other move key sent as an escape sequence is never counted and always
# moves, so a held Down whose repeats arrive bunched still moves; a held j or k bunched three or
# more to a read is taken as text. Keys pressed one at a time arrive one per read.
BURST_BYTES = 3
BURST_QUIET = 0.2
PASTE_LOST = 1.0                 # a marked paste whose end mark has not come after this much quiet has ended
NOTICE_SECONDS = 3               # how long the hint line says how the list is used, after a key it does not use
DRAIN_READS = 64                 # at most this many reads of the keys waiting when a list opens (_waiting_input)
# After a key the list does not use (a digit, a letter, a paste), Space and Enter do nothing for
# HOLD_SECONDS but keep that notice showing; a move (an arrow, j, k) or the second passing ends
# the hold. Text typed by hand arrives one key per read, which the burst rule cannot tell from
# keys, so without the hold "4" and Enter typed by the numbered prompt's habit would take the
# highlighted row, and "1 3" and Enter would tick it. One second is longer than the gap between
# keys typed in a row and shorter than reading the notice takes, so Enter pressed again after
# reading it works.
HOLD_SECONDS = 1.0
GAP = "  "                       # between the list's columns, as between the table's
# When a row of the list is wider than the terminal, its prose columns (what a model needs, what a
# benchmark measures) narrow to PROSE_FLOOR cells before any other column narrows, their text
# wrapping under the column: 16 cells keeps a few words to a line where a sliver would stack them
# one per line. WORD_FLOOR is the narrowest any column gets when the terminal is too narrow even for
# the columns' longest words, which are then broken.
PROSE_FLOOR = 16
WORD_FLOOR = 4
# When the terminal has no room for the name column in full beside every other column at its
# longest word, each row is drawn stacked (_List.layout): the name on lines of its own, the other
# cells below it, starting STACK_INDENT cells further in than the name, so they read as its details.
STACK_INDENT = 2
# A name too wide for its line breaks at its spaces, and a word of it still too wide after these
# characters (_wrap_name): a repo id "owner/model-name_v2.1" breaks into its parts, not mid-word.
NAME_BREAKS = "/-_."
SEQUENCE_KEYS = {b"\x1b[A": "up", b"\x1bOA": "up", b"\x1b[B": "down", b"\x1bOB": "down",
                 b"\x1b[5~": "page-up", b"\x1b[6~": "page-down",
                 b"\x1b[H": "home", b"\x1bOH": "home", b"\x1b[1~": "home", b"\x1b[7~": "home",
                 b"\x1b[F": "end", b"\x1bOF": "end", b"\x1b[4~": "end", b"\x1b[8~": "end",
                 b"\x1b[D": "left", b"\x1bOD": "left", b"\x1b[C": "right", b"\x1bOC": "right",
                 b"\x1b[200~": "paste-start", b"\x1b[201~": "paste-end"}   # bracketed paste (PASTE_ON)
BYTE_KEYS = {b"\r": "enter", b"\n": "enter", b" ": "space", b"k": "up", b"j": "down",
             b"h": "left", b"\x7f": "left", b"\x08": "left", b"l": "right",
             b"q": "quit", b"\x03": "interrupt"}   # only lowercase q, Esc and Ctrl-C leave; Ctrl-C always
# Left (or h, or Backspace) goes back one question where there is one to go back to (the list's `back`),
# and is a key the list does not use where there is none; Right (or l) does what Enter does, everywhere.
MOVES = ("up", "down", "page-up", "page-down", "home", "end")
STYLES = {"dim": ("\x1b[2m", "\x1b[22m"), "bold": ("\x1b[1m", "\x1b[22m"),
          "heading": ("\x1b[1;4m", "\x1b[22;24m"), "cyan": ("\x1b[36m", "\x1b[39m"),
          "yellow": ("\x1b[33m", "\x1b[39m")}
COLOURS = ("cyan", "yellow")      # the styles NO_COLOR drops (_paint); the others are emphasis, kept
REVERSE, NO_REVERSE = "\x1b[7m", "\x1b[27m"   # the highlighted row
ANSI_CODE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")   # the codes the list draws with (_cells)
HIDE_CURSOR, SHOW_CURSOR, CLEAR_DOWN = "\x1b[?25l", "\x1b[?25h", "\x1b[J"
# While the list is open the terminal is asked to mark pastes (bracketed paste), so a paste of any
# length, even "4" and Enter, is ignored whole; a terminal that does not know the mode ignores it,
# and the burst rule (BURST_BYTES) still catches a paste of three or more printable bytes.
PASTE_ON, PASTE_OFF = "\x1b[?2004h", "\x1b[?2004l"
# What the hint line says after a key the list does not use, longest first (the longest that fits).
NOTICE_ONE = ("Only these keys work here. Up/Down (or j/k): move   Enter: choose   q, Esc or Ctrl-C: quit",
              "Only these keys work: Up/Down move, Enter choose, q/Esc/Ctrl-C quit",
              "Keys: Up/Down, Enter, q to quit", "Up/Down Enter q")
NOTICE_SEVERAL = ("Only these keys work here. Up/Down or j/k: move   Space: tick   Enter: take   q/Esc/Ctrl-C: quit",
                  "Only these keys work: Up/Down move, Space tick, Enter take, q/Esc/Ctrl-C quit",
                  "Keys: Up/Down, Space, Enter, q to quit", "Up/Down Space Enter q")
# The same where a question before the list can be gone back to (the list's `back`): the back key too.
NOTICE_ONE_BACK = ("Only these keys work here. Up/Down (or j/k): move   Enter: choose   Left (or h): back   "
                   "q, Esc or Ctrl-C: quit",
                   "Only these keys work: Up/Down move, Enter choose, Left back, q/Esc/Ctrl-C quit",
                   "Keys: Up/Down, Enter, Left, q to quit", "Up/Down Enter Left q")
NOTICE_SEVERAL_BACK = ("Only these keys work here. Up/Down or j/k: move   Space: tick   Enter: take   "
                       "Left or h: back   q/Esc/Ctrl-C: quit",
                       "Only these keys work: Up/Down move, Space tick, Enter take, Left back, q/Esc/Ctrl-C quit",
                       "Keys: Up/Down, Space, Enter, Left, q to quit", "Up/Down Space Enter Left q")


def _escape_end(data, at):
    """Where the escape sequence starting at data[at] (an Esc) ends: (index of its last byte, or
    None while it is unfinished, and whether it is a sequence at all). A CSI ("Esc [") ends at its
    first byte in 0x40..0x7e, its other bytes being 0x20..0x3f; a byte outside both ends a broken
    CSI just before it. An SS3 ("Esc O") is three bytes when its third is a final byte (0x40..0x7e);
    with any other third byte it is two (Alt and O), so it cannot swallow the Esc of a paste's end
    mark or a Ctrl-C. Esc then Esc, or Esc then Ctrl-C: the first is the Esc key (and the Ctrl-C is
    still read). Esc then any other byte (Alt and a key) is two bytes, which no list key is."""
    kind = data[at + 1:at + 2]
    if not kind:
        return None, True
    if kind == b"[":
        for i in range(at + 2, len(data)):
            if 0x40 <= data[i] <= 0x7e:
                return i, True
            if not 0x20 <= data[i] <= 0x3f:
                return i - 1, True
        return None, True
    if kind == b"O":
        if at + 2 >= len(data):
            return None, True
        return (at + 2 if 0x40 <= data[at + 2] <= 0x7e else at + 1), True
    if kind in (b"\x1b", b"\x03"):
        return at, False
    return at + 1, True


def _keys(data, final):
    """Split typed bytes into [(key name or None, its bytes)], and the start of an escape sequence
    still arriving. With `final` (ESCAPE_WAIT passed with nothing more), a lone Esc is the Esc key,
    which quits, and an unfinished sequence is dropped. A sequence no key here has (Alt and a
    letter, a function key, a mouse report) is a key named None, which the list does not use."""
    keys, at = [], 0
    while at < len(data):
        byte = data[at:at + 1]
        if byte != b"\x1b":
            keys.append((BYTE_KEYS.get(byte), byte))
            at += 1
            continue
        end, sequence = _escape_end(data, at)
        if not sequence:                 # Esc, then Esc or Ctrl-C: the first is the Esc key
            keys.append(("quit", byte))
            at += 1
            continue
        if end is None:                  # unfinished: wait for the rest, unless nothing more is coming
            if not final:
                break
            keys.append(("quit", byte) if at + 1 == len(data) else (None, data[at:]))
            at = len(data)
            break
        keys.append((SEQUENCE_KEYS.get(data[at:end + 1]), data[at:end + 1]))
        at = end + 1
    return keys, data[at:]


def _printable_bytes(keys):
    """How many of `keys` are one printable byte (ASCII 0x20..0x7e, or a byte of a UTF-8 character):
    what a paste is made of. DEL (0x7f, Backspace's byte) counts too, because it is the column or
    row byte of a mouse report at 95, whose other bytes must not act alone. Escape sequences (an
    arrow, a paste mark) do not count."""
    return sum(1 for _, raw in keys if len(raw) == 1 and (0x20 <= raw[0] <= 0x7f or raw[0] >= 0x80))


def _clean(text):
    """A text safe to write to the terminal as it is: every control character becomes "?"."""
    return "".join(ch if ch.isprintable() else "?" for ch in str(text))


def _pad(text, width, justify="left"):
    """`text` padded with spaces to `width` cells (on the left for justify="right"). Never cut: the
    list's texts are wrapped to their column's width first (_wrap)."""
    pad = " " * max(0, width - cell_len(text))
    return pad + text if justify == "right" else text + pad


def _wrap(text, width):
    """`text` as lines of at most `width` cells, broken at spaces, with nothing left out. A text that
    fits is one line, exactly as written; "" is one empty line. A word wider than `width` is broken
    between characters, which happens only when the terminal is too narrow for the list's words
    (_List.columns keeps every column at least as wide as its longest word while it can)."""
    if cell_len(text) <= width:
        return [text]
    width = max(1, width)
    lines, line = [], ""
    for word in text.split():
        while cell_len(word) > width:              # a word wider than the column: in pieces
            if line:
                lines.append(line)
                line = ""
            head = _head(word, width)
            lines.append(head)
            word = word[len(head):]
        if not word:
            continue
        if line and cell_len(line) + 1 + cell_len(word) <= width:
            line += " " + word
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines or [""]


def _head(text, width):
    """The longest start of `text` at most `width` cells wide, and at least its first character (one
    character wider than a column of 1 cell). A mark of no width stays with the character before it."""
    head = ""
    for ch in text:
        if cell_len(head + ch) > width:
            break
        head += ch
    return head or text[0]


def _wrap_name(text, width):
    """A name as lines of at most `width` cells, with nothing left out: whole when it fits; else
    broken at its spaces, as many words to a line as fit; a word wider than a line broken after the
    characters of NAME_BREAKS, as many of its parts to a line as fit, and a part still wider than a
    line between characters."""
    if cell_len(text) <= width:
        return [text]
    width = max(1, width)
    breaks = re.escape(NAME_BREAKS)
    lines, line = [], ""
    for word in text.split():
        parts = [word] if cell_len(word) <= width else re.findall(f"[^{breaks}]+[{breaks}]*|[{breaks}]+", word)
        for k, part in enumerate(parts):
            joined = line + (" " if k == 0 and line else "") + part
            if line and cell_len(joined) <= width:
                line = joined
                continue
            if line:
                lines.append(line)
            line = part
            while cell_len(line) > width:          # a part wider than a line: between characters
                head = _head(line, width)
                lines.append(head)
                line = line[len(head):]
    if line or not lines:
        lines.append(line)
    return lines


def _cells(line):
    """The cells a drawn line takes on the screen (its ANSI codes take none)."""
    return cell_len(ANSI_CODE.sub("", line))


def _longest_word(text):
    """The cells of the widest word of `text` (0 for an empty text)."""
    return max((cell_len(word) for word in text.split()), default=0)


def _paint(parts, width, color=True):
    """One line from [(text, style)], cut to `width` cells, with ANSI codes for the styles (STYLES;
    without colour, only the COLOURS are dropped)."""
    line, room = "", width
    for text, style in parts:
        if room <= 0:
            break
        if cell_len(text) > room:
            text = set_cell_size(text, room)
        room -= cell_len(text)
        if style and text and (color or style not in COLOURS):
            start, end = STYLES[style]
            text = start + text + end
        line += text
    return line


def _size():
    """(columns, lines) of the terminal standard output is, read fresh (a resize changes it)."""
    try:
        size = os.get_terminal_size(sys.stdout.fileno())
        return size.columns, size.lines
    except OSError:
        return 80, 24


def _write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def _waiting_input(fd):
    """(the bytes already waiting on `fd`, whether the input has ended), read without waiting for
    more: at most DRAIN_READS reads, since a key held down keeps input coming."""
    data = b""
    for _ in range(DRAIN_READS):
        oneshot.stop_checkpoint()
        if not select.select([fd], [], [], 0)[0]:
            return data, False
        chunk = _read(fd)
        if not chunk:
            return data, True
        data += chunk
    return data, False


def _read(fd):
    """What one read of the terminal gives; b"" at the end of input, as also when the terminal is
    gone and refuses the read (EIO)."""
    try:
        return os.read(fd, 1024)
    except OSError:
        return b""


def _drop_dead_output():
    """After the terminal has gone: point standard output and error, where what is still buffered
    for them can no longer be written, at /dev/null, so that it is dropped quietly instead of failing
    when the program ends (Python would print "Exception ignored ... Input/output error" and end with
    status 120). A stream that can still be written (a file, a pipe) is left as it is."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except OSError:
            try:
                null = os.open(os.devnull, os.O_WRONLY)
                os.dup2(null, stream.fileno())
                os.close(null)
            except (OSError, ValueError):
                pass


@dataclass(frozen=True)
class _Shape:
    """How the list's rows are drawn at one width (_List.layout).

    cols     (kind, index, width, justify, style) for each column, the name first
    stacked  each row is its name on lines of its own, the other cells below it, indented
    each     (stacked only) the other cells each on lines of their own: no room for them side by side
    """
    cols: tuple
    stacked: bool = False
    each: bool = False


def _with_back(words):
    """Hint wordings (longest first) with the back key put just before the quit key, in each wording's own
    form: "Left: back" among "key: what" parts, "Left back" among comma-separated ones, "Left" among bare
    keys. Every hint wording ends with its quit key in one of those three forms."""
    forms = (("   q: quit", "   Left: back   q: quit"), (", q quit", ", Left back, q quit"), (" q", " Left q"))
    out = []
    for text in words:
        end, new = next((end, new) for end, new in forms if text.endswith(end))
        out.append(text[:-len(end)] + new)
    return tuple(out)


class _List:
    """One menu asked as a list at the terminal (choose_one, choose_several). `cursor` and `top` are
    indexes into the menu's lines (one per row or heading); `ticked` holds the ticked ones. `back` is True
    when an earlier question can be gone back to: then Left, h or Backspace leave the list with BACK."""

    def __init__(self, menu, label, several, default=None, ticked=(), back=False):
        self.menu, self.label, self.several, self.back = menu, label, several, back
        self.lines = list(menu.rows)
        self.choosable = [i for i, row in enumerate(self.lines) if isinstance(row, Row) and not row.why_not]
        if not self.choosable:
            raise ValueError(f"{menu.title}: no row can be chosen")
        self.values = dict(zip(self.choosable, values(menu)))
        self.ticked = {i for i in self.choosable if self.values[i] in ticked} if several else set()
        self.cursor = (min(self.ticked) if self.ticked else
                       next((i for i in self.choosable if self.values[i] == default), self.choosable[0]))
        self.top, self.window, self.scrolls, self.layouts = 0, 1, False, {}
        self.measures = None                    # the columns' texts and natural widths (measured())
        self.notice_until, self.hold_until, self.quiet_until, self.pasting = 0.0, 0.0, 0.0, False
        self.color = "NO_COLOR" not in os.environ

    # ---- keys

    def press(self, key):
        """Apply one key: "done" (Enter, or Right), "back" (Left, h or Backspace, where `back` allows it),
        "quit" (q, Esc), else None after moving or ticking (Ctrl-C never gets here: loop() leaves on it
        first). Inside a marked paste every key is ignored until its end, each one renewing the notice
        and the hold. Any other key (a letter, a digit, Q, Ctrl-D, Tab, Alt and a key, Space where one
        row is chosen, a back key where there is nothing to go back to, the start of a paste) does
        nothing but make the hint line say how the list is used and hold Space, Enter and the back keys
        (notice), so a Backspace pressed to take back a digit typed by habit goes nowhere. A held key
        does nothing but keep the notice showing; it does not lengthen the hold. A move or a tick ends
        the notice and the hold, so the usual hint comes back."""
        if self.pasting:
            self.pasting = key != "paste-end"
            self.notice()                    # the hold runs from the paste's last byte
            return None
        if key == "quit":
            return "quit"
        going_back = key == "left" and self.back
        if (key in ("enter", "right", "space") or going_back) and self.holding():
            self.notice_until = time.monotonic() + NOTICE_SECONDS
            return None
        if key in ("enter", "right"):
            return "done"
        if going_back:
            return "back"
        if key == "space" and self.several:
            self.ticked ^= {self.cursor}
        elif key not in MOVES:
            self.pasting = key == "paste-start"
            self.notice()
            return None
        self.notice_until = self.hold_until = 0.0
        at, last = self.choosable.index(self.cursor), len(self.choosable) - 1
        step = {"up": -1, "down": 1, "page-up": -self.window, "page-down": self.window,
                "home": -len(self.lines), "end": len(self.lines)}.get(key, 0)
        self.cursor = self.choosable[max(0, min(last, at + step))]
        return None

    def take(self, key, raw):
        """Apply one key read outside a burst of pasted text, given by its name (`key`, as _keys names it)
        and its bytes (`raw`): "done", "quit" or None as press() returns, or "drop" for the rest of the
        read to be dropped unread. Here every key is press()'s; the settings screen (_Settings) reads
        its own keys and the typed line's first."""
        return self.press(key)

    def typing(self):
        """True while a value is typed in the hint line's place (_Settings); never in a list that types nothing."""
        return False

    def typed_lines(self, width):
        """The lines that stand in the hint line's place while a value is typed there (_Settings); none
        in a list that types nothing, which shows the hint (render)."""
        return []

    def notice(self):
        """After a key the list does not use: the hint line says how the list is used, for
        NOTICE_SECONDS or until a move or a tick, and Space and Enter are held for HOLD_SECONDS."""
        now = time.monotonic()
        self.notice_until, self.hold_until = now + NOTICE_SECONDS, now + HOLD_SECONDS

    def noticing(self):
        return time.monotonic() < self.notice_until

    def holding(self):
        return time.monotonic() < self.hold_until

    def swallow(self, keys):
        """The keys of one read that is pasted text (a burst of BURST_BYTES printable bytes or more,
        or more input before BURST_QUIET seconds of quiet after one), in order: each is ignored,
        Enter, q and Space included, with the notice and the hold, except a move key sent as an
        escape sequence (an arrow) outside a marked paste, which moves as always. Only the marks of
        a paste are followed, so a paste that goes on into the next read is still ignored to its end."""
        for key, raw in keys:
            if key in MOVES and len(raw) > 1 and not self.pasting:
                self.press(key)              # an arrow is a key, never text
                continue
            if key in ("paste-start", "paste-end"):
                self.pasting = key == "paste-start"
            self.quiet_until = time.monotonic() + BURST_QUIET
            self.notice()

    def chosen(self):
        """The line indexes taken: the ticked rows in menu order, else the highlighted row."""
        return sorted(self.ticked) if self.several and self.ticked else [self.cursor]

    # ---- layout

    def columns(self, width):
        """[(kind, index, width, justify, style)] for the list's columns at this width: the name, a
        mark column ("marks") when any row has marks, then the menu's other columns (layout())."""
        return self.shape(width).cols

    def shape(self, width):
        """The _Shape of the list at this width. It depends only on the width, so it is kept for each
        width seen (a key does not change it)."""
        if width not in self.layouts:
            self.layouts[width] = self.layout(width)
        return self.layouts[width]

    def layout(self, width):
        """How the rows are drawn at this width. No text is ever cut, no column hidden, and no column
        narrower than its longest word while there is another way.

        As a table when it fits: the name column as wide as its longest name, and every other column
        at least as wide as its longest word (a header's words count). Each column starts as wide as
        its longest text, so on a wide terminal every row is one line. When a row is wider than the
        width, columns narrow one cell at a time, their texts wrapping under the column (fit()).

        Otherwise, and also when the table would take more lines (every line of the list and its
        headers: height()) than the stacked rows, stacked: each row is its name on lines of its own (a name too
        wide for its line breaks at its spaces, then after NAME_BREAKS, then between characters:
        _wrap_name), and below it, STACK_INDENT cells further in, the other cells side by side as a
        small table narrowed the same way (fit()), or, when even they do not fit at their longest
        words, each cell on lines of its own, wrapped at words to the width. Only a word wider than a
        whole line is then broken. So the table, which narrows its prose as far as its longest word,
        never shows rows of five or six lines where stacked rows would take two."""
        name, others = self.measured()[0], self.measured()[1:]
        table = self.fit([name], others, width - self.prefix())
        stacked = self.stacked(name, others, width)
        if table is not None:
            table = _Shape(self.col_tuples([name] + table))
            if self.height(table, width) <= self.height(stacked, width):     # the table on a tie
                return table
        return stacked

    def stacked(self, name, others, width):
        """The stacked _Shape at this width (layout())."""
        name = dict(name, width=min(name["width"], width - self.prefix()))
        beneath = self.fit([], others, width - self.indent()) if others else []
        if beneath is not None:
            return _Shape(self.col_tuples([name] + beneath), stacked=True)
        each = [dict(c, width=max(1, width - self.indent())) for c in others]
        return _Shape(self.col_tuples([name] + each), stacked=True, each=True)

    def height(self, shape, width):
        """The lines the whole list takes in `shape` at this width: every menu line (headings and rows
        that cannot be chosen included, since they are drawn too) and the column headers."""
        heads = len(self.header_lines(shape.cols, width, shape)) if self.header_shown() else 0
        return heads + sum(len(self.row_lines(i, shape.cols, width, shape)) for i in range(len(self.lines)))

    def measured(self):
        """The list's columns as dicts: kind and index, natural width (its longest text, header
        included), longest word, whether it is prose (a ratio column), and the texts shown in it (one
        per row that can be chosen, then the header's). Worked out once: they do not depend on the width."""
        if self.measures is None:
            rows = [self.lines[i] for i in self.choosable]
            specs = [("cell", 0)] + ([("marks", None)] if any(r.mark or r.tags for r in rows) else [])
            specs += [("cell", j) for j in range(1, len(self.menu.columns))]
            header = self.header_shown()
            self.measures = []
            for kind, j in specs:
                pool = rows if kind == "marks" or j else [r for r in self.lines if isinstance(r, Row)]
                texts = [_clean(self.text(kind, j, r)) for r in pool]
                if header and kind == "cell":
                    texts.append(self.menu.columns[j].header)
                natural = max(cell_len(text) for text in texts)
                if natural or j == 0:
                    shown = [_clean(self.text(kind, j, r)) for r in rows]   # the chosen rows' texts, and the header's
                    shown += [self.menu.columns[j].header if kind == "cell" else ""] if header else []
                    self.measures.append({"kind": kind, "j": j, "width": natural,
                                          "word": max(map(_longest_word, texts)),
                                          "prose": kind == "cell" and "ratio" in self.menu.columns[j].options,
                                          "shown": shown})
        return self.measures

    def fit(self, fixed, cols, room):
        """Copies of the columns `cols` narrowed until, with the `fixed` ones (never narrowed) and GAP
        between them all, they take at most `room` cells; None when they cannot without a column
        narrower than its longest word. They narrow one cell at a time, in this order until it fits:
        the prose (ratio) columns down to PROSE_FLOOR cells, which keeps a few words to a line; the
        other columns down to their longest word; the prose down to its longest word. Each cell goes
        to the column of the group whose narrowing adds the fewest lines (the widest of those), so
        the rows stay as short as the room allows."""
        cols = [dict(c, lines=[1] * len(c["shown"])) for c in cols]
        prose = [c for c in cols if c["prose"]]
        every = fixed + cols

        def over():
            return len(GAP) * (len(every) - 1) + sum(c["width"] for c in every) - room

        def height(column, lines):
            """The lines of the rows that can be chosen (and the header) with `column` wrapped as `lines`."""
            return sum(max([lines[r]] + [c["lines"][r] for c in cols if c is not column]) for r in range(len(lines)))

        def narrow(pool, floor):
            while over() > 0:
                wide = [c for c in pool if c["width"] > floor(c)]
                if not wide:
                    return
                tries = {id(c): [len(_wrap(text, c["width"] - 1)) for text in c["shown"]] for c in wide}
                best = min(wide, key=lambda c: (height(c, tries[id(c)]), -c["width"]))
                best["width"] -= 1
                best["lines"] = tries[id(best)]

        narrow(prose, lambda c: max(PROSE_FLOOR, c["word"]))
        narrow([c for c in cols if not c["prose"]], lambda c: c["word"])
        narrow(prose, lambda c: c["word"])
        return cols if over() <= 0 else None

    def col_tuples(self, cols):
        """The (kind, index, width, justify, style) of each column dict, for drawing."""
        out = []
        for c in cols:
            options = self.menu.columns[c["j"]].options if c["kind"] == "cell" else {}
            style = "cyan" if c["kind"] == "marks" else ("dim" if options.get("style") == "dim" else "")
            out.append((c["kind"], c["j"], c["width"], options.get("justify", "left"), style))
        return tuple(out)

    def text(self, kind, j, row):
        """A row's text in one list column: its marks, or its cell (empty when it has fewer cells)."""
        return self.marks(row) if kind == "marks" else (row.cells[j] if j < len(row.cells) else "")

    def marks(self, row):
        return ", ".join(list(row.tags) + ([row.mark] if row.mark else []))

    def prefix(self):
        """Cells before the name: the pointer ("> "), and a tick box ("[x] ") where several may be chosen."""
        return 2 + (4 if self.several else 0)

    def indent(self):
        """Cells before what a stacked row draws under its name (STACK_INDENT further in than the name)."""
        return self.prefix() + STACK_INDENT

    def header_shown(self):
        """Column headers are shown when a column after the name has one (the table's "download")."""
        return any(c.header for c in self.menu.columns[1:])

    # ---- drawing

    def side_by_side(self, lead, lead_style, blocks, width, open_end=False):
        """Lines from column blocks [(lines, width, justify, style)] set side by side, GAP between
        the columns: `lead` (the pointer and tick box) before the first line, as many spaces before
        the others, and every text padded to its column (the last left unpadded when open_end), so a
        text that wrapped stays under its own column."""
        out = []
        for k in range(max(len(lines) for lines, _, _, _ in blocks)):
            parts = [(lead, lead_style) if k == 0 else (" " * cell_len(lead), "")]
            for b, (lines, w, justify, style) in enumerate(blocks):
                text = lines[k] if k < len(lines) else ""
                text = text if open_end and b == len(blocks) - 1 else _pad(text, w, justify)
                parts.append(((GAP if b else "") + text, style))
            out.append(_paint(parts, width, self.color))
        return out

    def header_lines(self, cols, width, shape=None):
        """The column headers, dim, each wrapped under its column like a cell, in the rows' shape:
        stacked, the name's header on a line of its own and the others' below it, indented. When
        the other cells are each on lines of their own there are no columns to head, and no headers.
        `shape` is the list's own at this width unless given (layout() compares two)."""
        shape = shape or self.shape(width)
        if shape.each:
            return []
        blocks = [(_wrap(self.menu.columns[j].header if kind == "cell" else "", w), w, justify, "dim")
                  for kind, j, w, justify, _ in cols]
        if not shape.stacked:
            return self.side_by_side(" " * self.prefix(), "", blocks, width)
        lines = self.side_by_side(" " * self.prefix(), "", blocks[:1], width) if self.menu.columns[0].header else []
        if any(line for block in blocks[1:] for line in block[0]):
            lines += self.side_by_side(" " * self.indent(), "", blocks[1:], width)
        return lines

    def row_lines(self, index, cols, width, shape=None):
        """The lines of one menu line: a heading (heading_lines), a row that
        cannot be chosen (its name, then its reason, wrapped, beside the name when there is room for
        its longest word and else under it), or a row (each cell wrapped under its column, or
        stacked: the name, then the other cells under it; the highlighted row reversed on all its
        lines, padded to its widest). One line unless a text is wider than its column. `shape` is the
        list's own at this width unless given (layout() compares two)."""
        row, pad = self.lines[index], " " * self.prefix()
        if isinstance(row, Heading):
            return self.heading_lines(row, width)
        shape, name_width = shape or self.shape(width), cols[0][2]
        names = _wrap_name(_clean(row.cells[0]), name_width)
        if row.why_not:
            reason, room = _clean(row.why_not), width - self.prefix() - name_width - len(GAP)
            if not shape.stacked and room >= min(cell_len(reason), max(PROSE_FLOOR, _longest_word(reason))):
                blocks = [(names, name_width, "left", "dim"), (_wrap(reason, room), room, "left", "dim")]
                return self.side_by_side(pad, "", blocks, width, open_end=True)
            under = width - self.indent()
            return (self.side_by_side(pad, "", [(names, name_width, "left", "dim")], width, open_end=True)
                    + self.side_by_side(" " * self.indent(), "", [(_wrap(reason, under), under, "left", "dim")],
                                        width, open_end=True))
        here = index == self.cursor
        tick = ("[x] " if index in self.ticked else "[ ] ") if self.several else ""
        lead, lead_style = (">" if here else " ") + " " + tick, "bold" if here else ""
        cells = [(_wrap(_clean(self.text(kind, j, row)), w), w, justify, style) for kind, j, w, justify, style in cols]
        cells[0] = (names,) + cells[0][1:]
        if not shape.stacked:
            lines = self.side_by_side(lead, lead_style, cells, width)
        else:
            lines = self.side_by_side(lead, lead_style, cells[:1], width)
            under = " " * self.indent()
            if shape.each:
                for (texts, w, _, style), (kind, j, _, _, _) in zip(cells[1:], cols[1:]):
                    if _clean(self.text(kind, j, row)):
                        lines += self.side_by_side(under, "", [(texts, w, "left", style)], width, open_end=True)
            elif any(_clean(self.text(kind, j, row)) for kind, j, _, _, _ in cols[1:]):
                lines += self.side_by_side(under, "", cells[1:], width)
        if not here:
            return lines
        widest = max(map(_cells, lines))
        return [REVERSE + line + " " * (widest - _cells(line)) + NO_REVERSE for line in lines]

    def heading_lines(self, heading, width):
        """A heading's lines, wrapped like a row, never cut: its title at words to the width (a word
        wider than a line broken between characters), and its note, dim, beside a one-line title when
        there is room there for its longest word (and PROSE_FLOOR cells, unless the whole note fits),
        else under the title, indented like a stacked row's cells, wrapped at words to the width."""
        pad, note = " " * self.prefix(), _clean(heading.note or "")
        titles = _wrap(_clean(heading.title), width - self.prefix())
        room = width - self.prefix() - cell_len(titles[0]) - len(GAP)
        if note and len(titles) == 1 and room >= min(cell_len(note), max(PROSE_FLOOR, _longest_word(note))):
            notes = _wrap(note, room)
            beside = [(titles[0], "heading")] + [(" " * cell_len(titles[0]), "")] * (len(notes) - 1)
            return [_paint([(pad, ""), beside[k], (GAP + line, "dim")], width, self.color)
                    for k, line in enumerate(notes)]
        lines = [_paint([(pad, ""), (title, "heading")], width, self.color) for title in titles]
        under = width - self.indent()
        return lines + [_paint([(" " * self.indent(), ""), (line, "dim")], width, self.color)
                        for line in (_wrap(note, under) if note else [])]

    def hint(self, width):
        """The one line naming the keys, then how many rows are ticked and, when the list scrolls,
        which row of how many is highlighted: in the longest wording that fits the width, dropping
        the place before shortening the keys. While noticing (after a key the list does not use),
        the line says instead which keys work here (NOTICE_ONE, NOTICE_SEVERAL)."""
        if self.noticing():               # after a key the list does not use: how it is used, in bold
            words = self.notice_words()
            return _paint([(next((t for t in words if cell_len(t) <= width), words[-1]), "bold")], width, self.color)
        words = self.hint_words()
        ticked = f"{len(self.ticked)} ticked" if self.several and self.ticked else ""
        at = self.choosable.index(self.cursor) + 1
        places = ((f"{at} of {len(self.choosable)}", f"{at}/{len(self.choosable)}", "")
                  if self.scrolls else ("",))     # the place goes before the keys shorten
        tries = [GAP.join(filter(None, (keys, ticked, place))) for keys in words for place in places]
        return _paint([(next((t for t in tries if cell_len(t) <= width), tries[-1]), "dim")], width, self.color)

    def hint_words(self):
        """The hint line's wordings of the keys, longest first (hint() takes the longest that fits), with the
        back key before the quit key when an earlier question can be gone back to (_with_back)."""
        if self.several:
            words = ("Up/Down: move   Space: tick   Enter: take the ticked, or this one   q: quit",
                     "Up/Down move, Space tick, Enter take, q quit", "Up/Down Space Enter q")
        else:
            words = ("Up/Down: move   Enter: choose   q: quit", "Up/Down move, Enter choose, q quit", "Up/Down Enter q")
        return _with_back(words) if self.back else words

    def notice_words(self):
        """What the hint line says after a key the list does not use, longest first."""
        if self.several:
            return NOTICE_SEVERAL_BACK if self.back else NOTICE_SEVERAL
        return NOTICE_ONE_BACK if self.back else NOTICE_ONE

    def scroll(self, heights, room):
        """Move the window (self.top, the first menu line shown) so the highlighted row shows whole,
        every line of it, with the headings and rows that cannot be chosen just above it (moving up)
        or just below it (moving down) when they fit; at the end of the list the window stays full.
        `heights` holds each menu line's count of lines, `room` the lines the window has. Sets
        self.window (the menu lines shown, each whole: Page Up/Down's step) and self.scrolls (not
        every line shows)."""
        n, cur = len(self.lines), self.cursor

        def fits(first, last):
            return sum(heights[i] for i in range(first, last + 1)) <= room

        before = [i for i in self.choosable if i < cur]
        after = [i for i in self.choosable if i > cur]
        if cur < self.top:
            top = cur
            while top - 1 > (before[-1] if before else -1) and fits(top - 1, cur):
                top -= 1
            self.top = top
        elif not fits(self.top, cur):
            bottom = cur
            while bottom + 1 < (after[0] if after else n) and fits(cur, bottom + 1):
                bottom += 1
            top = bottom
            while top > 0 and fits(top - 1, bottom):
                top -= 1
            self.top = min(top, cur)
        while self.top > 0 and fits(self.top - 1, n - 1):     # the end of the list fills the window
            self.top -= 1
        shown, used = 0, 0
        for i in range(self.top, n):
            if used + heights[i] > room:
                break
            used, shown = used + heights[i], shown + 1
        self.window = max(1, shown)
        self.scrolls = self.top > 0 or self.top + shown < n

    def render(self, columns, rows):
        """The region's lines for a terminal this size (at most rows - 1 lines while they fit, each
        narrower than the terminal): the title, the column headers, the window onto the menu, and
        the hint line (or, while a value is typed, the typed line in its place, on as many lines as it
        needs: typed_lines). Nothing else is drawn under the list. The window shows whole rows only: a row
        whose lines do not all fit at the bottom waits for the next scroll rather than show cut, and
        while the list scrolls blank lines keep the hint in its place. A highlighted row taller than
        the whole window (long prose in a short terminal) is the window alone: its first lines, the
        last of them a mark of how many more are hidden (cut_row), so nothing is hidden unmarked.
        The list may use the whole width (its columns are only as wide as their texts); MAX_WIDTH
        bounds only the numbered tables."""
        width = max(10, columns - 1)
        cols = self.columns(width)
        title = [_paint([(line, "bold")], width, self.color) for line in _wrap(_clean(self.menu.title), width)]
        heads = self.header_lines(cols, width) if self.header_shown() else []
        typed = self.typed_lines(width)
        room = max(1, rows - 1) - len(title) - (len(typed) or 1)   # less the title and the hint (or typed line)
        if room - len(heads) < 1:                             # a very short terminal: the rows come first
            heads = []
        room = max(1, room - len(heads))
        blocks = [self.row_lines(i, cols, width) for i in range(len(self.lines))]
        self.scroll([len(block) for block in blocks], room)
        if len(blocks[self.cursor]) > room:                   # then the window holds that row alone
            body = self.cut_row(blocks[self.cursor], room, width)
        else:
            body = [line for block in blocks[self.top:self.top + self.window] for line in block]
        if self.scrolls:
            body += [""] * (room - len(body))
        return title + heads + body + (typed or [self.hint(width)])   # the hint last: it names the place scroll() set

    def cut_row(self, lines, room, width):
        """The highlighted row's `lines` cut to a window of `room` lines: its first lines, and as the
        last one a dim mark, reversed like the row, of how many lines are hidden; in a window of one
        line, the mark takes the end of its first line instead."""
        if room > 1:
            hidden = len(lines) - (room - 1)
            mark = _paint([(" " * self.prefix(), ""), (self.hidden_mark(hidden, width - self.prefix()), "dim")],
                          width, self.color)
            widest = max(map(_cells, lines[:room - 1]))
            return lines[:room - 1] + [REVERSE + mark + " " * max(0, widest - _cells(mark)) + NO_REVERSE]
        words = self.hidden_mark(len(lines) - 1, width // 2)
        whole = ANSI_CODE.sub("", lines[0]).rstrip()
        first = set_cell_size(whole, max(0, width - cell_len(words) - 1))
        if len(first) < len(whole) and whole[len(first)] != " " and first.rfind(" ") > self.prefix():
            first = first[:first.rfind(" ")]               # end at a word, not inside one
        first = first.rstrip()
        return [REVERSE + _paint([(first + " ", ""), (words, "dim")], width, self.color) + NO_REVERSE]

    def hidden_mark(self, hidden, room):
        """What cut_row says of `hidden` lines of the highlighted row: the longest wording that fits
        in `room` cells."""
        lines = "line" if hidden == 1 else "lines"
        words = (f"{hidden} more {lines} of this row hidden: make the terminal taller to see them",
                 f"{hidden} more {lines} hidden: make the terminal taller", f"{hidden} more {lines} hidden",
                 f"{hidden} more", f"+{hidden}")
        return next((text for text in words if cell_len(text) <= room), words[-1])

    def draw(self):
        """Clear the region from its first line down, draw it for the terminal's size now, and put
        the cursor back on its first line. Returns that size."""
        size = _size()
        lines = self.render(*size)
        _write("\r" + CLEAR_DOWN + "\r\n".join(lines) + (f"\x1b[{len(lines) - 1}A" if len(lines) > 1 else "") + "\r")
        return size

    # ---- the question

    def run(self):
        """Ask (ask()), then say in one plain line what was chosen ("<label>: <names>"), so the scrollback
        keeps a record, and return the values chosen, in menu order. Left by a back key, nothing is said
        and a Back is returned (left_back)."""
        if self.ask() == "back":
            return self.left_back()
        taken = self.chosen()
        say(f"{self.label}: {', '.join(_clean(self.lines[i].cells[0]) for i in taken)}")
        if self.several:
            return Picked((self.values[i] for i in taken), ticked=bool(self.ticked))
        return [self.values[i] for i in taken]

    def left_back(self):
        """What a list left by a back key returns: BACK, keeping where several may be chosen the ticked rows'
        values, so they start ticked when the question is next asked, or with nothing ticked the highlighted
        row's, so it starts highlighted (Picked)."""
        if self.several:
            if self.ticked:
                return Back(kept=Picked((self.values[i] for i in sorted(self.ticked)), ticked=True))
            return Back(kept=Picked([self.values[self.cursor]], ticked=False))
        return BACK

    def ask(self):
        """Draw the list and read keys until Enter ("done") or a back key ("back"), and return which. q, Esc or
        Ctrl-C (or the end of input) quits the program with status 0, as q does at the numbered question. On the
        way out the terminal's settings are restored first, in a finally of their own that no failed write can
        skip; then the region is cleared, the cursor shown and the paste marks turned off, as far as the
        terminal can still be written to. When the terminal is gone (it hung up: the end of input) there is
        nothing to restore, and the program leaves quietly with status 0, or with the status it was already
        leaving with (a hangup's), without an error at exit about output it can no longer write
        (_drop_dead_output)."""
        print(flush=True)                                 # one blank line, as before every table
        show_menu_notes(self.menu)
        fd = sys.stdin.fileno()
        try:
            saved = termios.tcgetattr(fd)
        except termios.error:                             # the terminal is gone already: the input has ended
            _drop_dead_output()
            sys.exit(0)
        raw = termios.tcgetattr(fd)
        raw[0] &= ~(termios.ICRNL | termios.IXON)          # Enter reads as \r; Ctrl-S and Ctrl-Q are keys
        raw[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN)   # Ctrl-C reads as a key
        raw[6][termios.VMIN], raw[6][termios.VTIME] = 1, 0
        outcome = "quit"
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, raw)
            _write(HIDE_CURSOR + PASTE_ON)
            outcome = self.loop(fd)
        finally:
            with oneshot.uninterrupted(cleanup=True):
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
                except termios.error:                 # the terminal is gone: it has no settings to restore
                    outcome = "gone"
                finally:
                    try:
                        _write("\r" + CLEAR_DOWN + SHOW_CURSOR + PASTE_OFF)
                    except OSError:                   # the terminal is gone: nothing left to tidy
                        pass
                if outcome == "gone":
                    _drop_dead_output()
        if outcome in ("quit", "gone"):
            sys.exit(0)
        return outcome

    def loop(self, fd):
        """Read keys and redraw until Enter ("done"), a back key ("back"), a quitting key ("quit") or the end of input
        ("gone": the terminal hung up). A Ctrl-C anywhere in a read leaves at once, whatever came
        with it, inside a paste too. Otherwise the keys of one read are pasted text, ignored but for
        arrows (swallow), when they hold BURST_BYTES printable bytes or more, or arrive less than
        BURST_QUIET seconds after such a read. Bytes read together with the key that ends the
        question are dropped, not kept for the next one: the next question may be a typed one (a
        principal's name), whose letters must never act as keys of a later list (a "q" would quit).
        While a value is typed (_Settings), the keys are text and not a burst, and a key that ends the
        typed line drops the rest of its read the same way (take() returns "drop").
        The hint is drawn again when its notice runs out."""
        pending, size, waited, fresh = b"", self.draw(), False, False
        # Then read, once, whatever input is already waiting, before the first key is read, and throw
        # it away, unless it holds a Ctrl-C: then leave, as a Ctrl-C does anywhere in the list. Keys
        # pressed before the list was on screen (an Enter pressed again while the models are read
        # from the Hub, keys typed ahead while the launcher starts or between two questions) are held
        # by the terminal and would otherwise act the moment the list opens: an Enter would take its
        # first row unseen. A Ctrl-C pressed then (to leave a slow screen) means to leave, and never
        # picks anything. Reading just after the first draw, not when the mode is switched before it,
        # leaves no gap in which a key pressed before the list was visible could slip through; no one
        # can see the list and press a key within the microseconds between the draw and the read.
        # Every key after that is read as usual.
        waiting, ended = _waiting_input(fd)
        if ended:
            return "gone"
        if b"\x03" in waiting:
            return "quit"
        noticed = self.noticing()
        while True:
            oneshot.stop_checkpoint()
            keys, pending = _keys(pending, final=waited)
            if any(key == "interrupt" for key, _ in keys):   # Ctrl-C: before any other rule
                return "quit"
            now = time.monotonic()
            if self.pasting and now > self.quiet_until + PASTE_LOST:
                self.pasting = False                       # its end mark never came
            if (fresh and keys and not self.typing()
                    and (_printable_bytes(keys) >= BURST_BYTES or now < self.quiet_until)):
                self.swallow(keys)
            else:
                for key, raw in keys:
                    outcome = self.take(key, raw)
                    if outcome == "drop":
                        break
                    if outcome:
                        return outcome
                if self.pasting and keys:              # a marked paste goes on: its end is still awaited
                    self.quiet_until = now + BURST_QUIET
            if keys or _size() != size or self.noticing() != noticed:
                size, noticed = self.draw(), self.noticing()
            ready, _, _ = select.select([fd], [], [], ESCAPE_WAIT if pending else POLL)
            oneshot.stop_checkpoint()
            data = _read(fd) if ready else b""
            oneshot.stop_checkpoint()
            if ready and not data:                        # end of input: the terminal is gone
                return "gone"
            pending, waited, fresh = pending + data, not data, bool(data)


# ---------------------------------------------------------------- the settings screen, a list with a typed line
#
# The settings screen (settings()) is a list whose rows are the items and whose columns are the
# Settings: the list's own layout, drawing, scrolling and keys, plus one key per setting. That key
# opens a typed line in the hint line's place, for the highlighted row, so nothing is ever drawn under
# the list but that one line (on more lines only when the terminal is too narrow for it). While it is
# open every key is text, not a list key: printable characters are typed (at most TYPED_LIMIT),
# Backspace takes the last one back, Enter takes the value (an empty line keeps the current one; a wrong
# one is said, in yellow before the question, and asked again), Esc leaves the line with nothing
# changed, and Ctrl-C quits, as everywhere in a list. A paste is typed too, its line breaks dropped.
# Excess characters are not drawn, but their presence makes Enter refuse the line and ask again.

TYPED_LIMIT = 32                 # printable characters allowed in a typed setting
BACKSPACE = (b"\x7f", b"\x08")
CURSOR = REVERSE + " " + NO_REVERSE   # where the next character goes (the list hides the terminal's own cursor)


class _Settings(_List):
    """The settings screen at a terminal (settings()). `current` holds each row's {setting name: value},
    changed in place; the menu the list draws is built from it again after every change (refresh), so
    a row shows its new value at once. `editing` is the Setting being typed for the highlighted row
    (None while the list is moved through), `typed` what has been typed, and `reason` why the last
    value typed was refused (said until the line is next taken or left). `said` is the line a setting's key
    gave on a row that cannot be changed (Setting.fixed), shown in the hint line's place until the next key."""

    def __init__(self, title, item_header, items, columns, current, back=False):
        """Build the settings list and track accepted typed cell positions for its result,
        including a result saved while going back to the previous question."""
        keys = [column.key for column in columns]
        if (len(set(keys)) != len(keys)
                or any(len(key) != 1 or not key.islower() or key.encode() in BYTE_KEYS for key in keys)):
            raise ValueError(f"{title}: each setting needs a key of its own, one lowercase letter no list key is")
        self.item_header, self.items, self.settings, self.current = item_header, list(items), tuple(columns), current
        self.typed_cells = set()
        self.keyed = {column.key.encode(): column for column in columns}
        self.said = ""
        self.reset_edit()
        super().__init__(self.build(title), title, several=False, back=back)

    def reset_edit(self, column=None, reason=""):
        """Start an empty attempt at `column`, with a reason on retry, or close the editor when there is no column."""
        self.editing, self.typed, self.reason, self.typed_overflow = column, "", reason, False

    def build(self, title):
        """The menu the list draws: the items' names, then one cell per setting, as each value is shown now."""
        return Menu(title, (Column(self.item_header),) + tuple(Column(column.name) for column in self.settings),
                    tuple(Row((item,) + tuple(column.shown(row, values[column.name]) for column in self.settings))
                          for row, (item, values) in enumerate(zip(self.items, self.current))))

    def refresh(self):
        """Draw the rows from `current` again: a value changed, so the texts and widths measured are old."""
        self.menu = self.build(self.menu.title)
        self.lines = list(self.menu.rows)
        self.measures, self.layouts = None, {}

    # ---- keys

    def take(self, key, raw):
        """A key of the typed line while it is open (type_key); else a setting's key opens it for the
        highlighted row (outside a paste: a pasted letter opens nothing), unless that row cannot be changed
        (Setting.fixed), whose reason is then said in the hint line's place until the next key; every other key
        is the list's (press)."""
        if self.editing is not None:
            return self.type_key(key, raw)
        self.said = ""
        column = None if self.pasting else self.keyed.get(raw)
        if column is None:
            return self.press(key)
        fixed = column.fixed_reason(self.cursor)
        if fixed:
            self.said = fixed
            return None
        self.reset_edit(column)
        self.notice_until = self.hold_until = 0.0
        return None

    def typing(self):
        return self.editing is not None

    def type_key(self, key, raw):
        """One key of the typed line: the paste marks are followed, so a pasted line break takes
        nothing; Esc (the key itself, not the start of a sequence) leaves the line unchanged; Enter
        takes the value (submit); Backspace takes back the last displayed character. Printable ASCII
        characters beyond the limit make the whole attempt too long. Other keys (arrows, Tab, non-ASCII)
        are ignored. Leaving the line or taking a value drops the rest of the read ("drop"), as the end
        of a question does."""
        if key in ("paste-start", "paste-end"):
            self.pasting = key == "paste-start"
        elif raw == b"\x1b":
            self.reset_edit()
            return "drop"
        elif key == "enter":
            return None if self.pasting else self.submit()
        elif raw in BACKSPACE:
            self.typed = self.typed[:-1]
        elif len(raw) == 1 and 0x20 <= raw[0] < 0x7f:
            if len(self.typed) < TYPED_LIMIT:
                self.typed += raw.decode("ascii")
            else:
                self.typed_overflow = True
        return None

    def submit(self):
        """Enter in the typed line: nothing typed keeps the current value; a value the setting's check
        takes and the row's rule allows (Setting.refusal) becomes the row's, shown at once, and the line closes;
        a refused one is said (reason) and asked again, the line emptied."""
        column, values = self.editing, self.current[self.cursor]
        if self.typed_overflow:
            self.reset_edit(column, f"The value is too long (at most {TYPED_LIMIT} characters).")
            return "drop"
        text = self.typed.strip()
        if text:
            try:
                value = column.check(text)
            except ValueError as err:
                self.reset_edit(column, str(err))
                return "drop"
            refused = column.refusal(self.cursor, value)
            if refused:
                self.reset_edit(column, refused)
                return "drop"
            values[column.name] = value
            self.typed_cells.add((self.cursor, column.name))
            self.refresh()
        self.reset_edit()
        return "drop"

    # ---- drawing

    def typed_lines(self, width):
        """The typed line, in the hint line's place: the reason a value was refused (yellow), then the
        setting's question for the highlighted row and what has been typed, then the cursor. One line
        when it fits; else the reason on lines of its own and the question wrapped as names are
        (_wrap_name: whole words, a long name broken after NAME_BREAKS), never cut, every line narrower
        than the terminal."""
        if self.editing is None:          # what a fixed row's key said, if anything (no cursor: nothing is typed)
            return [_paint([(line, "yellow")], width, self.color) for line in _wrap(_clean(self.said), width)] \
                if self.said else []
        column, room = self.editing, width - 1          # the cursor takes the last line's last cell
        text = column.question(_clean(self.items[self.cursor]), self.current[self.cursor][column.name],
                               row=self.cursor) + self.typed
        reason = _clean(self.reason)
        if reason and cell_len(reason) + len(GAP) + cell_len(text) <= room:
            return [_paint([(reason, "yellow"), (GAP + text, "")], room, self.color) + CURSOR]
        lines = [_paint([(line, "yellow")], width, self.color) for line in _wrap(reason, width)] if reason else []
        texts = [text] if cell_len(text) <= room else _wrap_name(text, room)
        return lines + [_paint([(line, "")], room, self.color) for line in texts[:-1]] + \
            [_paint([(texts[-1], "")], room, self.color) + CURSOR]

    def setting_keys(self):
        """The settings' keys as the hint wordings name them, longest to shortest: "t: temperature" (each
        such, three spaces apart), "t temperature" (comma-separated) and "t" (space-separated)."""
        return ("   ".join(f"{column.key}: {column.name}" for column in self.settings),
                ", ".join(f"{column.key} {column.name}" for column in self.settings),
                " ".join(column.key for column in self.settings))

    def hint_words(self):
        """The list's hint with each setting's key between the moves and Enter, which continues."""
        keys, short, letters = self.setting_keys()
        words = (f"Up/Down: move   {keys}   Enter: continue   q: quit",
                 f"Up/Down move, {short}, Enter continue, q quit", f"Up/Down {letters} Enter q")
        return _with_back(words) if self.back else words

    def notice_words(self):
        """The notice after a key the screen does not use, naming the setting keys too."""
        keys, short, letters = self.setting_keys()
        back, back_short, back_key = ("   Left (or h): back", ", Left back", " Left") if self.back else ("", "", "")
        return (f"Only these keys work here. Up/Down (or j/k): move   {keys}   Enter: continue{back}   "
                "q, Esc or Ctrl-C: quit",
                f"Only these keys work: Up/Down move, {short}, Enter continue{back_short}, q/Esc/Ctrl-C quit",
                f"Keys: Up/Down, {letters.replace(' ', ', ')}, Enter{back_key.replace(' ', ', ')}, q to quit",
                f"Up/Down {letters} Enter{back_key} q")

    # ---- the question

    def run(self):
        """Ask (the list's ask()), then say every row's values in one plain line ("Settings: model-1
        temperature 0.7; model-2 temperature 0"), and return the row values and accepted edits.
        Left by a back key, nothing is said and Back keeps the same result, so the screen can show
        these values and remember which were typed when it is next asked."""
        went_back = self.ask() == "back"
        result = SettingsResult(self.current, frozenset(self.typed_cells))
        if went_back:
            return Back(kept=result)
        say(f"{_clean(self.menu.title)}: " + "; ".join(
            f"{_clean(item)} " + ", ".join(f"{column.name} {column.shown(row, values[column.name])}"
                                           for column in self.settings)
            for row, (item, values) in enumerate(zip(self.items, self.current))))
        return result

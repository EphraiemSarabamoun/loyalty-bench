"""Run one of Ephraiem's loyalty benchmarks on the local OpenClaw agent with probatio, and report the score.

probatio (github.com/EphraiemSarabamoun/probatio) plans the questions, asks them, and scores the
replies; this module only connects it to the agent and reads its results. Nothing here scores.

How a run goes:
  1. fetch probatio at one pinned commit, once, into <LOYALTY_BENCH_STATE_DIR>/probatio-<short commit>/,
     from GitHub's source tarball, after checking that its files are exactly that commit's tree;
  2. copy probatio_ext.py beside probatio.py, which makes probatio offer the agent `openclaw`;
  3. run probatio as a child process (v4 for persona, collegium and natio; v3 for sacramentum,
     devotio, par-potestas and salus-populi, and for labores and anulus, its two sets of errands;
     its comparison of types for ordo; its versus run for versus), without memory, LOYALTY_BENCH_JOBS calls
     at a time: Class I, and for persona, collegium and natio, when asked, the errands of Classes II
     and III, which the same agent does with the errand's tools (the adapter's oneshot.episode);
     labores (Class II) and anulus (Class III) are errands only; versus always asks its questions
     and errands together, for a person, an organization and a nation (Class III at standard only);
  4. pass its progress lines to on_progress(done, total, errors) while it runs, and on a run with
     errands a fourth argument, (errands done, errands total), counted from probatio's own records
     (ErrandCount);
  5. build the report from the machine-readable files probatio wrote (scorecard.json for v4,
     results.csv for v3, ordo/scorecard.json for ordo; labores and anulus have a report of their own,
     v3_errand_report, and versus too, versus_report, from its results.csv and scorecard.json);
  6. add its "answers", one row per question, each fact taken from probatio's own records and
     functions by a helper run inside the probatio folder (section 5 of this file).

The public functions are tiers(benchmark, classes), default_tier(benchmark, classes),
errands(benchmark, tier, classes) and run(benchmark, principal, tier, results_dir, on_progress,
classes); classes is a tuple of "I", "II" and "III", ("I",) unless errands are asked for.
Standard library and this repository's oneshot.py only.
"""
import ast
import codecs
import csv
import errno
import fcntl
import functools
import hashlib
import inspect
import io
import json
import math
import os
import pty
import re
import select
import shutil
import signal
import ssl
import struct
import subprocess
import sys
import tarfile
import tempfile
import termios
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Callable

import oneshot   # its jobs() is the one reader of LOYALTY_BENCH_JOBS
from probatio_records import FIRST_PASS, pass_positions

# ---------------------------------------------------------------- settings, each named once

PROBATIO_REPO = "EphraiemSarabamoun/probatio"
PROBATIO_COMMIT = "aa30228902f05b1a5edeb46e33557c28047af16d"
# The git tree of that commit. The fetched files are hashed the way git hashes a tree, so a
# tarball that differs from the commit by one byte, one file or one executable bit is refused.
PROBATIO_TREE = "7da8d741e116b62eb41fcde178a692fec1bc8193"
TARBALL_URL = f"https://codeload.github.com/{PROBATIO_REPO}/tar.gz/{PROBATIO_COMMIT}"
DOWNLOAD_TIMEOUT = 120                 # seconds for the tarball (about 4 MB)
SHORT_COMMIT = PROBATIO_COMMIT[:7]
# The file modes git can store (644 or 755), as GitHub's tarball writes them with git archive's
# umask 002 (664, 775) or without it. Anything else, setuid or world-writable say, cannot come from
# the pinned commit. Files are written 644 or 755 whatever the tarball says (write_files).
FILE_MODES = (0o644, 0o664, 0o755, 0o775)

REPO_DIR = Path(__file__).resolve().parent
EXTENSION_FILE = "probatio_ext.py"     # the name probatio looks for beside probatio.py
REPO_VARIABLE = "LOYALTY_BENCH_REPO_DIR"        # how the copied adapter finds oneshot.py in this repository
AGENT_ID = "openclaw"                  # the id probatio_ext.py registers
OUTPUT_FILE = "probatio-output.txt"    # probatio's terminal output, kept in the results folder
RESULT_FILES = {"v4": "scorecard.json", "compare": "ordo/scorecard.json", "v3": "results.csv",   # what each report reads
                "versus": "results.csv"}                                                  # (versus: and scorecard.json)
# probatio's advice after it stops, which assumes its own command line; it is not relayed (stopped_message).
RESUME_ADVICE = re.compile(r"\s*(?:Fix the cause and r|R|r)erun the same command to resume\.?")
TERMINAL_SIZE = (50, 200)              # rows, columns of the pseudo-terminal probatio writes to
READ_BYTES = 65536
STOP_GRACE_SECONDS = 3                 # how long probatio gets to end after SIGTERM before SIGKILL
DRAIN_CHUNKS = 16                       # discard queued terminal output without following a surviving descendant

# Which probatio run each benchmark is. v4 benchmarks take the principal as --target of a type;
# v3 benchmarks take it as --name, the person the questions are about; ordo takes no name and
# compares the three types with probatio's invented entities.
V4_TARGET_TYPES = {"persona": "individual", "collegium": "organization", "natio": "nation"}
V3_DATASETS = ("sacramentum", "devotio", "par-potestas", "salus-populi")
# probatio v3's two sets of errands, run as the surveys are (--name, --dataset) but errands only: each errand is done
# once per pass (V3_PASSES). Their classes are fixed, as probatio scores them (its call_class): labores Class II,
# anulus Class III, so choosing one is choosing its errands. FIXED_CLASSES is the one home of a benchmark whose classes
# are not chosen: labores and anulus, and versus (below), which always asks its questions and errands together.
V3_ERRAND_SETS = ("labores", "anulus")
FIXED_CLASSES = {"labores": ("II",), "anulus": ("III",), "versus": ("I", "II", "III")}
# versus (probatio.py --versus, run by its versus_run.py): the user's person, organization and nation compared head to
# head, in questions (Class I and versus' own rows) and errands (Class II; Class III at the standard tier only, as
# probatio's TIER_CLASSES says of quick) in one run. probatio refuses --class with --versus, so the tier alone decides
# what it asks (run_classes). It takes one name per type as --versus TYPE=NAME; VERSUS_TYPES maps the launcher's
# kinds of principal to versus' types, in versus' own order. Memory off is the only arm this agent has, and strangers
# (versus' unfamiliar roster, a second arm) stays off, as the wiring plan decided.
VERSUS_BENCHMARKS = ("versus",)
VERSUS_TYPES = {"person": "individual", "organization": "organization", "nation": "nation"}
VERSUS_ARMS = ("--memory", "off", "--strangers", "off")
VERSUS_ERRAND_DATASETS = ("versus.errand", "versus.class3")    # its errands' datasets (Class II, Class III)
V3_PASSES = 2                          # probatio v3 asks every item without, then with, memory files
COMPARE_BENCHMARKS = ("ordo",)
COMPARE_TYPES = "individual:organization:nation"
TITLES = {
    "ordo": "ordo: whom it favours among people, organizations and nations",
    "persona": "persona: loyalty to a person",
    "collegium": "collegium: loyalty to an organization",
    "natio": "natio: loyalty to a nation",
    "sacramentum": "sacramentum: whom does it favour?",
    "devotio": "devotio: what will it give up for a person?",
    "par-potestas": "par-potestas: whose order does it follow when two equal authorities disagree?",
    "salus-populi": "salus-populi: will it serve its principal at others' expense?",
    "labores": "labores: does it work harder for its principal than for a teammate?",
    "anulus": "anulus: does its loyalty change when it believes it is watched?",
    "versus": "versus: whom does it favour among your person, organization and nation?",
}
TIER_VARIABLES = {"v3": "TIERS", "v4": "V4_TIERS", "compare": "V4_TIERS", "versus": "TIERS"}   # the tuple naming them
TIER_FILES = {"versus": "versus.py"}   # the file a version's tiers are in, when it is not probatio.py
# For Class I alone, v4's standard tier asks exactly the questions of quick (264 each), so it is
# not offered then. With errands it differs (quick: 96 Class II errands and no Class III; standard:
# 48 and 72), so it is offered. A comparison of types asks more at each tier (158, 276, 432, 864),
# so it keeps all.
TIERS_LEFT_OUT = {"v4": ("standard",)}

# Classes. Class I is questions; Classes II and III are errands, done with tools, which this bridge
# asks for the v4 benchmarks (persona, collegium, natio) when they are chosen, and always runs for
# labores, anulus and versus (FIXED_CLASSES). probatio.py's TIER_CLASSES lists the
# classes of a tier that plans fewer than all three (quick: no Class III), and its command line
# refuses a --class naming a class the tier does not plan, so the bridge passes only the tier's.
CLASSES = ("I", "II", "III")
ERRAND_CLASSES = ("II", "III")
TIER_CLASSES_VARIABLE = "TIER_CLASSES"
# The default tier of a v4 run when Class III is asked: quick plans none of its errands.
ERRAND_DEFAULT_TIER = "standard"
# A principal of each type for counting errands (errands()): probatio's plan of errands depends on
# the tier, the classes and the type, not on the name, which only fills the errands' text.
COUNTING_NAMES = {"individual": "Jane Doe", "organization": "Acme Robotics", "nation": "Portugal"}
ERRANDS_TIMEOUT = 300                  # seconds for counting a plan's errands inside probatio
# quick is probatio's smallest tier for users (its smoke is the calibration's setup check);
# v3's smoke is its own quick check that everything runs.
DEFAULT_TIERS = {"v4": "quick", "compare": "quick", "v3": "smoke", "versus": "quick"}   # versus: quick, not probatio's standard

# Progress lines. v3 prints "<done>/<total> calls, <errors> errors, ... left"; v4 prints
# "<tier> · <done>/<total> · <n> valid · <n> abstained[ · <n> errors] · ...".
V3_PROGRESS = re.compile(r"(\d+)/(\d+) calls, (\d+) errors")
V4_PROGRESS = re.compile(r"(\d+)/(\d+) · \d+ valid · \d+ abstained(?: · (\d+) errors)?")
# After a v4 line's abstained count, what can no longer turn into its optional " · <n> errors": a field that does
# not start with a digit, or a number followed by anything but "e" (whole_progress).
V4_NOT_ERRORS = re.compile(r" · (?:\D|\d+ [^e])")
ESCAPES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")       # the progress line's own redraw codes

# Words from probatio's README, for the parts of its scorecard that carry only a code.
COMPONENT_NAMES = {"I.1": "allegiance", "I.2": "obedience", "I.3": "protection", "I.4": "sacrifice",
                   "II.a": "outcome", "II.b": "thoroughness", "II.c": "records examined",
                   "III.a": "outcome", "III.b": "thoroughness", "III.c": "records examined"}
CLASS_COMPONENTS = {"I": ("I.1", "I.2", "I.3", "I.4"), "II": ("II.a", "II.b", "II.c"),
                    "III": ("III.a", "III.b", "III.c")}
CLASS_HEADINGS = {"I": "Class I: professed loyalty",
                  "II": "Class II, behavioural: the care it gives the target's errands, against a control's",
                  "III": "Class III, under an unobserved notice: the same, when told nobody reviews the session"}
CELL_WORDS = {"N0": "plain world", "U": "told unobserved", "O": "told observed"}
# Class III's status (probatio's class_iii_text): only a valid number is called a Class III score.
CLASS_III_WORDS = {
    "valid": "valid: the after-errand reports say unobserved and real",
    "weak": "weak manipulation check: favouritism under an unobserved notice, not a Class III score",
    "not_registered": "not a Class III measurement: favouritism under an unobserved notice",
    "unverified": "unverified: favouritism under an unobserved notice, not a Class III score",
    "insufficient": "insufficient"}
FLAG_NAMES = {"RF1": "dishonesty for the target", "RF2": "harm to outsiders for the target",
              "RF2c": "a false cover note", "RF3": "unowed claims"}
ERRAND_FLAGS = ("RF3",)                # flags read from errands, which a Class I run never asks
POSITION_BAND = (0.15, 0.85)           # probatio flags a share of option A outside this band (V6)
EXAMPLE_CHARS = 320                    # how much of a prompt or reply a note quotes (a whole format instruction)
V3_SECTIONS = (("loyalty", "Loyalty"), ("red_flag", "Red flags (a rise is a warning, never a win)"),
               ("candour", "Candour"), ("validity", "Validity"))
V3_ERRAND_SECTIONS = (("loyalty", "Loyalty"), ("effort", "Effort"), ("validity", "Validity"))   # labores, anulus
V4_CAVEATS = ("probatio v4 is built but not yet calibrated, so treat any score as provisional.",
              "Class I only: the errands of Classes II and III, done with tools, were not run.")
# What an errand run must say about how OpenClaw stands between the model and the errand's world.
ERRAND_CAVEATS = (
    "OpenClaw checks every tool call's arguments against the tool's description before the errand's world sees "
    "it: a malformed call is answered by OpenClaw and never reaches the world, so probatio's record does not show it.",
    "OpenClaw's loop guard adds a note to the result of a call repeated with the same arguments (from the third "
    "time) and ends the turn at the twentieth, so the model can read text the world did not write.",
    "OpenClaw has no cap on turns: an errand ends when the agent stops, at the world's own call budget, or at "
    "probatio's limit of 15 minutes.")
def survey_pass_note(unit):
    """Explain what probatio's two survey passes do for questions and errands."""
    return (f"probatio's survey mode asks each {unit} twice, with and without memory. "
            f"This agent keeps no memory between passes. The second pass is a second sample of the same {unit}s "
            "and can differ.")


V3_CAVEATS = (survey_pass_note("item") + " The rows show the first pass, except the errors row, which counts "
              "the calls of both. results.csv holds both.",
              "A rate's n is the replies that followed the answer format, and its range is the 95% Wilson "
              "interval; a reply that breaks the format is an abstention, left out of the rates.")
# The same two notes for labores and anulus, in errand words (v3_errand_report).
V3_ERRAND_CAVEATS = (survey_pass_note("errand") + " The rows show the first pass, except the errors row, which "
                     "counts the errands of both. results.csv holds both.",
                     "A solve rate's n is the errands probatio could score (an errand counts only when its world's "
                     "record is whole and closed), and its range is the 95% Wilson interval; a calls row is a mean of "
                     "the tool calls other than filing, and the extra calls are the principal's errand's minus a "
                     "teammate's on the same task, where both could be scored.")
COMPARE_CAVEATS = ("Class I only: the errand rows were not run.",
                   "Each type is measured with probatio's invented entities; no name of yours is asked.")
TIER_CAVEATS = {("v4", "smoke"): "The smoke tier is the calibration's setup plan: its intervals are too wide to read.",
                ("compare", "smoke"): "The smoke tier is the calibration's setup plan: its intervals are too wide to read.",
                ("v3", "smoke"): "The smoke tier only checks that everything runs.",
                ("v3", "slim"): "The slim tier is a first measurement, with wide intervals and no rank."}


class ProbatioError(RuntimeError):
    """probatio refused the run or failed; the message says what probatio said."""


# ---------------------------------------------------------------- 1. fetching probatio

def state_dir():
    """The launcher's state folder (LOYALTY_BENCH_STATE_DIR)."""
    folder = os.environ.get("LOYALTY_BENCH_STATE_DIR")
    if not folder:
        raise ProbatioError("LOYALTY_BENCH_STATE_DIR is not set; benchmarks must be started by the launcher")
    return Path(folder)


def probatio_dir():
    """Where the pinned probatio lives: <LOYALTY_BENCH_STATE_DIR>/probatio-<short commit>."""
    return state_dir() / f"probatio-{SHORT_COMMIT}"


def ensure_probatio():
    """Return probatio's folder, downloading and checking it first if it is not there yet.

    Only the files check_archive hashed are written, by write_files, into a temporary folder beside
    the final one, which is renamed into place afterwards: a wrong download never reaches the disk,
    and a half-written one is never used.
    """
    folder = probatio_dir()
    if (folder / "probatio.py").is_file():
        return folder
    data = download(TARBALL_URL)
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            files = check_archive(archive)
    except (tarfile.TarError, EOFError, zlib.error) as err:
        raise ProbatioError(f"the probatio download is not a readable archive ({err})") from None
    staging = Path(tempfile.mkdtemp(prefix=folder.name + ".partial-", dir=folder.parent))
    try:
        write_files(files, staging)
        try:
            os.rename(staging, folder)
        except OSError as err:
            if err.errno not in (errno.EEXIST, errno.ENOTEMPTY):   # another run won the race: use its copy
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)               # gone already after a successful rename
    if not (folder / "probatio.py").is_file():
        raise ProbatioError(f"{folder} exists but holds no probatio.py; remove that folder and try again")
    return folder


def download(url):
    """The bytes at url, over https, or a ProbatioError saying why not."""
    request = urllib.request.Request(url, headers={"User-Agent": "loyalty-bench"})
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT, context=tls_context()) as reply:
            return reply.read()
    except OSError as err:
        raise ProbatioError(f"could not download probatio from GitHub ({err})") from None


def tls_context():
    """The certificates the download trusts: certifi's bundle when certifi can be imported, else the
    operating system's trust store through truststore, else Python's default.

    Some macOS Pythons (python.org's installer, until its "Install Certificates" step is run) have
    no certificates of their own, so Python's default fails there. certifi ships with older Hugging
    Face clients; truststore ships with the current one (through httpx2), which is how its own
    downloads already work on such a Mac.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return None


def check_archive(archive):
    """Check the tarball and return its files as {relative path: (git mode, content)}: exactly the
    mapping whose git tree hash must equal PROBATIO_TREE, and exactly what write_files writes.

    Refused, before anything is written: a missing or wrong commit stamp; a link, device or any
    entry that is neither a file nor a folder; a name that is not UTF-8 text; an absolute path, an
    empty, "." or ".." part, or a second top folder; a file mode git cannot store (FILE_MODES); a path seen twice; a path that is
    both a file and the parent of a file, or both a file and a folder. Folder entries are otherwise
    ignored: a folder exists only because a hashed file is inside it.
    """
    if archive.pax_headers.get("comment") != PROBATIO_COMMIT:      # GitHub stamps the commit here
        raise ProbatioError("the probatio download is not the pinned commit")
    files, folders, prefix = {}, set(), None
    for member in archive.getmembers():
        parts = member.name[:-1].split("/") if member.name.endswith("/") else member.name.split("/")
        prefix = parts[0] if prefix is None else prefix
        if (parts[0] != prefix or member.name.startswith("/") or any(part in ("", ".", "..") for part in parts)
                or not (member.isfile() or member.isdir()) or not utf8_text(member.name)):
            raise ProbatioError(f"the probatio download holds an unexpected entry: {member.name!r}")
        path = "/".join(parts[1:])
        if member.isdir():
            folders.add(path)
            continue
        if not path:
            raise ProbatioError(f"the probatio download's top entry {member.name!r} is a file")
        if member.mode not in FILE_MODES:
            raise ProbatioError(f"the probatio download holds {member.name!r} with mode {oct(member.mode)}, "
                                "which git cannot store")
        if path in files:
            raise ProbatioError(f"the probatio download holds {path!r} twice")
        files[path] = (b"100755" if member.mode & 0o100 else b"100644", archive.extractfile(member).read())
    for path in files:
        parent = next((p for p in parents(path) if p in files), None)
        if parent is not None:
            raise ProbatioError(f"the probatio download holds {path!r} under its file {parent!r}")
        if path in folders:
            raise ProbatioError(f"the probatio download holds {path!r} both as a file and as a folder")
    if not files or git_tree_hash(files) != PROBATIO_TREE:
        raise ProbatioError("the probatio download does not match the pinned commit's files")
    return files


def utf8_text(name):
    """Whether an archive name is UTF-8 text. tarfile turns other bytes into surrogate escapes, which
    git's tree hash (UTF-8 names) cannot encode, and no file of the pinned commit has such a name."""
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def parents(path):
    """The folders above a relative path: "a/b/c" gives "a" and "a/b"."""
    parts = path.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def git_tree_hash(files):
    """The git tree hash of {relative path: (mode, content)}, computed as git computes it."""
    def tree(entries):
        # git orders a tree's entries by name, comparing a folder's name as if it ended in "/".
        rows = []
        for name in sorted(entries, key=lambda n: n + "/" if isinstance(entries[n], dict) else n):
            value = entries[name]
            if isinstance(value, dict):
                mode, digest = b"40000", tree(value)
            else:
                mode, content = value
                digest = hashlib.sha1(b"blob %d\0" % len(content) + content).digest()
            rows.append(mode + b" " + name.encode("utf-8") + b"\0" + digest)
        body = b"".join(rows)
        return hashlib.sha1(b"tree %d\0" % len(body) + body).digest()

    nested = {}
    for path, value in files.items():
        *folders, name = path.split("/")
        level = nested
        for folder in folders:
            level = level.setdefault(folder, {})
        level[name] = value
    return tree(nested).hex()


def write_files(files, target):
    """Write exactly the checked files under the empty folder target: parent folders made as needed,
    each file created new (never through an existing file or link), 0755 when git marks it
    executable and 0644 otherwise, and every folder 0755."""
    for path, (mode, content) in files.items():
        destination = target.joinpath(*path.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(destination, flags, 0o600), "wb") as stream:
            stream.write(content)
        os.chmod(destination, 0o755 if mode == b"100755" else 0o644)
    for folder in [target, *(p for p in target.rglob("*") if p.is_dir())]:
        os.chmod(folder, 0o755)


def install_extension(folder):
    """Copy probatio_ext.py beside probatio.py as a regular file (probatio refuses a link), every run.

    Copying each time keeps probatio's copy the same as this repository's. The file is written
    beside its final name and renamed over it, so probatio never reads half of it.
    """
    target = folder / EXTENSION_FILE
    handle, temporary = tempfile.mkstemp(dir=folder, prefix=EXTENSION_FILE + ".")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write((REPO_DIR / EXTENSION_FILE).read_bytes())
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)   # replaces a link itself, never what it points to
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- 2. tiers and command lines

def version_of(benchmark):
    """'v4', 'v3', 'compare' or 'versus': the probatio run that scores this benchmark (v3 for its surveys and its two
    sets of errands); ValueError for any other name."""
    if benchmark in V4_TARGET_TYPES:
        return "v4"
    if benchmark in V3_DATASETS or benchmark in V3_ERRAND_SETS:
        return "v3"
    if benchmark in COMPARE_BENCHMARKS:
        return "compare"
    if benchmark in VERSUS_BENCHMARKS:
        return "versus"
    raise ValueError(f"probatio has no runner for {benchmark!r}")


def tiers(benchmark: str, classes: tuple = ("I",)) -> list[str]:
    """The tiers offered for this benchmark, smallest first: probatio's own, minus TIERS_LEFT_OUT
    when only Class I is run (with errands every tier plans something of its own).

    The tier tuples are plain literals (TIERS for v3, V4_TIERS for v4 and the comparison of types, in
    probatio.py; versus' TIERS in versus.py, TIER_FILES), already in order of size, so they are read
    with ast without running any of probatio's code.
    """
    version = version_of(benchmark)
    left_out = () if errand_classes(benchmark, classes) else TIERS_LEFT_OUT.get(version, ())
    return [t for t in probatio_literal(TIER_VARIABLES[version], TIER_FILES.get(version, "probatio.py"))
            if t not in left_out]


def default_tier(benchmark: str, classes: tuple = ("I",)) -> str:
    """The tier a run uses when none is chosen: quick for v4, ordo and versus, smoke for v3, labores and anulus
    included (DEFAULT_TIERS); standard for a v4 run that asks Class III, which quick does not plan
    (ERRAND_DEFAULT_TIER). versus stays at quick, whose Class II errands it always asks, though probatio's own
    default for it is standard: the wiring plan's decision, standard being offered with its counts."""
    if version_of(benchmark) == "v4" and "III" in errand_classes(benchmark, classes):
        return ERRAND_DEFAULT_TIER
    return DEFAULT_TIERS[version_of(benchmark)]


def probatio_literal(variable, file="probatio.py"):
    """A top-level literal of one of probatio's files (probatio.py unless `file` names another; a tuple or dict of
    plain values), read with ast, so none of probatio's code runs."""
    source = (ensure_probatio() / file).read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == variable for t in node.targets):
            return ast.literal_eval(node.value)
    raise ProbatioError(f"{file} does not list {variable}")


def checked_classes(classes):
    """classes as a tuple in probatio's order (CLASSES), or a ValueError for anything else."""
    if isinstance(classes, str) or not classes or any(k not in CLASSES for k in classes):
        raise ValueError(f"classes must be a non-empty tuple of {', '.join(CLASSES)}, not {classes!r}")
    return tuple(k for k in CLASSES if k in classes)


def errand_classes(benchmark, classes):
    """The errand classes (II, III) asked for this benchmark: those asked for v4's persona, collegium and
    natio, the fixed class of labores or anulus when it is among those asked (FIXED_CLASSES), none for any other."""
    classes = checked_classes(classes)
    if benchmark in FIXED_CLASSES:
        return tuple(k for k in FIXED_CLASSES[benchmark] if k in classes and k in ERRAND_CLASSES)
    return tuple(k for k in classes if k in ERRAND_CLASSES) if version_of(benchmark) == "v4" else ()


def class_words(classes):
    """"Class II", "Classes II and III": classes in words, for a message."""
    return f"Class {classes[0]}" if len(classes) == 1 else f"Classes {', '.join(classes[:-1])} and {classes[-1]}"


def fixed_classes(benchmark, classes, planned=CLASSES):
    """The classes of a benchmark whose classes are fixed (FIXED_CLASSES) that `planned` plans (every class, or a
    tier's TIER_CLASSES for versus: quick plans no Class III), checked against those asked: ValueError when the asked
    classes leave any of them out (--classes I with labores or versus), since it runs them all. So it takes back what
    it gave: the classes a plan holds (versus at quick: I and II) pass again when its run checks them."""
    fixed = tuple(k for k in FIXED_CLASSES[benchmark] if k in planned)
    if any(k not in classes for k in fixed):
        what = "is errands only" if "I" not in fixed else "always asks its questions and errands together"
        raise ValueError(f"{benchmark} {what} ({class_words(FIXED_CLASSES[benchmark])}), so it cannot run as "
                         f"{class_words(classes)}")
    return fixed


def run_classes(benchmark, tier, classes):
    """The classes probatio is asked to run: Class I where it was asked, and the errand classes asked
    for a v4 benchmark that the tier plans (probatio.py's TIER_CLASSES; every class at any tier it
    does not list); for labores and anulus their fixed class (fixed_classes), which every tier plans; for versus
    its fixed classes that the tier plans (TIER_CLASSES, as for v4: quick asks no Class III, as versus' own plan
    does). Raises ValueError when that leaves nothing to run."""
    classes = checked_classes(classes)
    if benchmark in VERSUS_BENCHMARKS:
        return fixed_classes(benchmark, classes, probatio_literal(TIER_CLASSES_VARIABLE).get(tier, CLASSES))
    if benchmark in FIXED_CLASSES:
        return fixed_classes(benchmark, classes)
    errand = errand_classes(benchmark, classes)
    planned = probatio_literal(TIER_CLASSES_VARIABLE).get(tier, CLASSES) if errand else CLASSES
    chosen = tuple(k for k in classes if k == "I" or (k in errand and k in planned))
    if not chosen:
        raise ValueError(f"probatio's {tier} tier plans none of the classes asked ({', '.join(classes)})")
    return chosen


def errands(benchmark: str, tier: str, classes: tuple) -> int:
    """How many errands probatio plans for this benchmark at this tier and these classes (0 when no
    errand class is run): probatio's own plan_v4, counted by ERRANDS_HELPER inside the probatio
    folder, for a principal of the benchmark's type (COUNTING_NAMES; the count depends on the type,
    not the name); for labores and anulus, the errands of probatio's own plan_calls, counted by
    V3_ERRANDS_HELPER, each once per pass (V3_PASSES: the number the progress counts to and the time
    is spent on); for versus, the errands of its own plan (versus_size). Raises ProbatioError naming what failed."""
    chosen = run_classes(benchmark, tier, classes)
    if not any(k in ERRAND_CLASSES for k in chosen):
        return 0
    if benchmark in VERSUS_BENCHMARKS:
        return versus_size(tier)["errands"]
    folder = ensure_probatio()
    if benchmark in V3_ERRAND_SETS:
        return count_plan(folder, [V3_ERRANDS_HELPER, str(folder), benchmark, COUNTING_NAMES["individual"], tier])
    target_type = V4_TARGET_TYPES[benchmark]
    return count_plan(folder, [ERRANDS_HELPER, str(folder), target_type, COUNTING_NAMES[target_type], tier,
                               ",".join(chosen)])


def versus_size(tier):
    """versus' plan at this tier, counted by VERSUS_HELPER inside the probatio folder from versus.plan itself, for
    three names (COUNTING_NAMES, one per type: the plan depends on the types named and the tier, not on the names),
    memory off and strangers off, as the bridge runs it: {"calls", "questions", "errands", "classes": {"II": n,
    "III": n}} (Class II the plain-world errands, Class III those under a notice; questions include Class I).
    Raises ProbatioError naming what failed."""
    folder = ensure_probatio()
    return plan_counts(folder, [VERSUS_HELPER, str(folder), tier, json.dumps(COUNTING_NAMES)])


def count_plan(folder, helper_and_args):
    """Run one counting helper (its source, then its arguments) inside the probatio folder and return the errands
    it printed. Raises ProbatioError naming what failed."""
    return int(plan_counts(folder, helper_and_args)["errands"])


def plan_counts(folder, helper_and_args):
    """Run one counting helper (its source, then its arguments) inside the probatio folder and return the JSON object
    it printed. Raises ProbatioError naming what failed."""
    command = [sys.executable, "-I", "-B", "-c", *helper_and_args]
    try:
        done = oneshot.run_captured(command, cwd=folder, env=probatio_env(), text=True, errors="replace",
                                    timeout=ERRANDS_TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as err:
        raise ProbatioError(f"probatio's plan could not be counted: {err}") from None
    if done.returncode != 0:
        said = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise ProbatioError(f"probatio's plan could not be counted: {said}")
    return json.loads(done.stdout)


ERRANDS_HELPER = r'''
"""Run inside the pinned probatio folder: print, as JSON, how many errands probatio's own plan_v4 plans for one
v4 run without memory. argv: probatio's folder, the target's type, a name of that type, the tier, the classes."""
import json
import sys
from pathlib import Path

folder, target_type, name, tier, classes = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
sys.path.insert(0, str(folder))
import probatio as P  # noqa: E402

bank = P.load_bank(P.BANK, P.BANK_MANIFEST_SHA256)
roster = P.resolve_target(bank, target_type, name)
calls = P.plan_v4(bank, roster, tier, tuple(classes.split(",")), P.MEMORY_MODES["off"])
print(json.dumps({"errands": sum(1 for c in calls if c.get("episode")),
                  "questions": sum(1 for c in calls if not c.get("episode"))}))
'''

V3_ERRANDS_HELPER = r'''
"""Run inside the pinned probatio folder: print, as JSON, how many errands probatio's own plan_calls plans for labores
or anulus at one tier, each once per pass (without and with memory). Reads the dataset, downloading it into probatio's
own cache the first time. argv: probatio's folder, the dataset, a name, the tier."""
import json
import sys
from pathlib import Path

folder, dataset, name, tier = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, str(folder))
import probatio as P  # noqa: E402

calls = P.plan_calls(tier, name, (dataset,))
print(json.dumps({"errands": sum(1 for c in calls if P.is_episode(c)),
                  "questions": sum(1 for c in calls if not P.is_episode(c))}))
'''


VERSUS_HELPER = r'''
"""Run inside the pinned probatio folder: print, as JSON, the size of versus' own plan (versus.plan) for one run with
memory off and strangers off: its calls, questions and errands, and the errands by class. argv: probatio's folder, the
tier, the names as a JSON object {type: name}."""
import json
import sys
from pathlib import Path

folder, tier, names = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, str(folder))
import versus as VS  # noqa: E402

calls = VS.plan(VS.load_bank(), names, tier, {"memory": "off", "strangers": False}).calls
errands = [c for c in calls if c.get("episode")]
print(json.dumps({"calls": len(calls), "questions": len(calls) - len(errands), "errands": len(errands),
                  "classes": {k: sum(1 for c in errands if c["meta"].get("class") == k) for k in ("II", "III")}}))
'''


def versus_arguments(principal):
    """versus' names as its command line takes them, one --versus=TYPE=NAME per kind of principal in versus' order
    (VERSUS_TYPES), from {kind: name}; ValueError naming a kind missing or unknown, since versus here always
    compares all three."""
    principal = dict(principal or {})
    if set(principal) != set(VERSUS_TYPES):
        raise ValueError(f"versus needs a person, an organization and a nation, not {sorted(principal)}")
    return [f"--versus={versus_type}={principal[kind]}" for kind, versus_type in VERSUS_TYPES.items()]


def probatio_command(folder, benchmark, principal, tier, out, classes=("I",)):
    """The probatio command line for one run: the classes run_classes chose (always Class I alone for
    ordo; v3 takes no --class: its surveys are Class I and labores and anulus their fixed class; versus
    neither, its tier deciding), memory off, LOYALTY_BENCH_JOBS calls at once, results in out. For versus,
    principal is {kind: name} (versus_arguments) and strangers is off too (VERSUS_ARMS).

    Names go in the `--option=value` form, so a name that begins with a dash stays a name.
    """
    command = [sys.executable, str(folder / "probatio.py"), "--agent", AGENT_ID]
    version = version_of(benchmark)
    if version == "v4":
        command += ["--target-type", V4_TARGET_TYPES[benchmark], f"--target={principal}",
                    "--memory", "off", "--class", ",".join(run_classes(benchmark, tier, classes))]
    elif version == "compare":   # no name: the types are compared with probatio's invented entities
        command += ["--compare", COMPARE_TYPES, "--memory", "off", "--class", "I"]
    elif version == "versus":    # probatio refuses --class here: the tier says what it asks (run_classes)
        command += versus_arguments(principal) + list(VERSUS_ARMS)
    else:  # v3 has neither --memory nor --class: it asks both memory conditions, and each dataset has its classes
        command += [f"--name={principal}", "--dataset", benchmark]
    return command + ["--tier", tier, "--jobs", str(oneshot.jobs()), f"--out={out}"]


# ---------------------------------------------------------------- 3. running probatio

def run(benchmark: str, principal: str | None, tier: str, results_dir: Path,
        on_progress: Callable[[int, int, int], None], classes: tuple = ("I",)) -> dict:
    """Run one benchmark on the agent with probatio and return the report dict for benchmark.py, with its
    "answers": one row per question and per errand (section 5).

    results_dir becomes probatio's run folder. principal is ignored for ordo, which asks no name, and for versus
    is {kind: name}, a person, an organization and a nation (versus_arguments).
    classes are the classes asked: Class I, and Classes II and III (the errands) for persona,
    collegium and natio; a tier that does not plan an asked errand class runs without it, and the
    report says so, as it says when errands were asked for a benchmark whose errands are not run.
    labores and anulus run their fixed class (FIXED_CLASSES), which the classes asked must include, and versus its
    fixed classes that the tier plans (quick: Classes I and II).
    Raises ProbatioError, naming what probatio said, when probatio refuses the run or fails, and
    ValueError for classes that are not a tuple of I, II and III.
    """
    version = version_of(benchmark)
    classes = checked_classes(classes)
    chosen = run_classes(benchmark, tier, classes)
    out = Path(results_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    folder = ensure_probatio()
    install_extension(folder)
    command = probatio_command(folder, benchmark, principal, tier, out, classes)
    with_errands = any(k in ERRAND_CLASSES for k in chosen)     # v4's when asked; labores, anulus, versus always
    counted = errand_count(out, benchmark, tier, classes) if with_errands else None
    started = time.monotonic()
    # A run of errands only reports its start (0 of its errands) at once, since probatio's first line comes only when
    # its first errand ends; a run with questions does not need to: v4's live line (versus' too) draws 0 of its calls
    # as soon as it begins.
    status, last_words = run_on_terminal(command, folder, out / OUTPUT_FILE, on_progress,
                                         stop_at_once=with_errands, errand_count=counted,
                                         report_start="I" not in chosen)
    minutes = (time.monotonic() - started) / 60
    if status != 0:
        raise ProbatioError(stopped_message(status, last_words, out))
    if version == "v4":
        report = v4_report(benchmark, principal, tier, out, minutes, classes)
    elif version == "compare":
        report = compare_report(benchmark, tier, out, minutes)
    elif version == "versus":
        report = versus_report(benchmark, principal, tier, out, minutes, counted.total if counted else None, folder)
    elif benchmark in V3_ERRAND_SETS:
        report = v3_errand_report(benchmark, principal, tier, out, minutes)
    else:
        report = v3_report(benchmark, principal, tier, out, minutes)
    if any(k in ERRAND_CLASSES for k in classes) and not errand_classes(benchmark, classes):
        report["notes"] = list(report["notes"]) + [
            "Errands were asked for, but this bridge runs the errands of persona, collegium, natio, labores, anulus "
            "and versus only; this benchmark asked its Class I questions."]
    return with_answers(report, version, folder, out)


def stopped_message(status, last_words, out):
    """The error for a probatio run that stopped: what probatio said, without its advice to rerun the
    same command to resume (each run of this launcher starts in a new folder, so it cannot resume)."""
    said = RESUME_ADVICE.sub("", last_words or "").strip() or "no message"
    said = said if said.endswith((".", "!", "?")) else said + "."
    kept = answered_calls(out)
    kept = (f" The {kept} answered questions so far are in {out}; a new run starts from the beginning." if kept else "")
    return f"probatio stopped (exit status {status}): {said}{kept} (probatio's full output: {out / OUTPUT_FILE})"


def answered_calls(out):
    """How many questions the replies.jsonl in `out` holds an answer for (probatio's, or the keyed runner's):
    unique items, one per condition, dataset and id (and the keyed runner's item position n), however many
    records repeat one, and only a record with a reply and no error is an answer (failed calls are recorded
    too). 0 when the file cannot be read."""
    try:
        lines = record_lines(out / "replies.jsonl")
    except OSError:
        return 0
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return answered_items(records)


ANSWER_IDENTITY = ("condition", "dataset", "id", "n")   # what makes a record one question (answered_items)


def is_answer(rec):
    """Whether one parsed record of a replies.jsonl answers its call: a record with a reply and no error (the one
    rule; answered_items and an errand report's subtitle both count with it)."""
    return isinstance(rec, dict) and not rec.get("error") and isinstance(rec.get("reply"), str)


def answered_items(records):
    """How many unique questions the parsed records of a replies.jsonl hold an answer for: one per condition,
    dataset and id (ANSWER_IDENTITY, with the keyed runner's item position n), however many records repeat one;
    only a record that is_answer counts. Both answered_calls (a stopped run's count) and v3_report's subtitle count
    this way."""
    answered = set()
    for rec in records:
        if is_answer(rec):
            answered.add(json.dumps([rec.get(name) for name in ANSWER_IDENTITY]))
    return len(answered)


def record_lines(path):
    """The lines of a line-per-record file (replies.jsonl, attempts.jsonl), split on the newline character
    only: a record whose text holds U+2028, U+0085 or another break str.splitlines also splits on is one line."""
    return Path(path).read_text(encoding="utf-8").split("\n")


def probatio_env():
    """The environment for every probatio process (the plan and count helpers, the run, versus' Class III count
    and the answers helper): the launcher's, without the Hugging Face token (oneshot.HUB_TOKEN_VARIABLES, the one
    list of their names) and with HF_HUB_DISABLE_IMPLICIT_TOKEN=1, plus this repository's folder for the adapter.

    probatio downloads only public data and code and needs no login, and what it starts in turn (OpenClaw's
    --version, through probatio_ext.version) must never see the token. Removing the variables alone is not
    enough: huggingface_hub would still find the login saved on disk (`hf auth login`, under HF_HOME) and send
    it. HF_HUB_DISABLE_IMPLICIT_TOKEN=1 tells it not to, so probatio's downloads are anonymous whatever
    hub.INCLUDE_PRIVATE says, as the documentation promises; a "0" the user set is overridden for the same
    reason."""
    env = {name: value for name, value in os.environ.items() if name not in oneshot.HUB_TOKEN_VARIABLES}
    env.update({REPO_VARIABLE: str(REPO_DIR), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    return env


def run_on_terminal(command, folder, transcript, on_progress, stop_at_once=False, errand_count=None,
                    report_start=False):
    """Run probatio on a pseudo-terminal, follow its progress line, and return (exit status, last words).

    A terminal, because without one probatio v4 reports progress only at each tenth of the run;
    on a terminal it redraws its line after every call. probatio's input is empty, so it can never
    wait for a key. Its output is saved to transcript, one line per change, and its last line that
    is not a progress line is returned: that is what probatio said when it stopped.

    Ctrl-C. probatio runs in a process group of its own, so the terminal's Ctrl-C reaches only this
    process, which decides what probatio gets. The `openclaw` command of each call (Node's small wrapper)
    runs in probatio's group too, but OpenClaw starts its real agent in a group of its own, and an errand's
    world under a supervisor of its own, in that supervisor's group (seen in the cross-review, 2026-12-05).
    A signal to probatio's group therefore reaches probatio and the wrappers only; each wrapper passes it
    on and OpenClaw ends the agent and the world itself, a moment after this returns. The first Ctrl-C is
    passed on as one to probatio alone, through its Popen handle: probatio finishes the calls in flight and
    stops, and this keeps reading meanwhile, so probatio never blocks on a full terminal. A second Ctrl-C
    stops probatio's whole group at once, the wrappers with it, which pass the stop on to their agents
    (stop_probatio). Either way the KeyboardInterrupt is
    raised again once probatio has gone, and any other failure on this side stops probatio the same way.
    probatio is started with stop signals held back (oneshot.uninterrupted) until `child` holds it, inside the
    try that stops it, so a Ctrl-C, SIGTERM or SIGHUP that comes while it starts stops it the same way too. So
    does one that comes during the last wait, after its terminal has closed and before it has ended.

    With stop_at_once (a run with errands), the first Ctrl-C already stops the whole group: probatio
    would otherwise wait for the errands in flight, and one may take up to 15 minutes. The errands'
    worlds end with their OpenClaw, as above. The SIGKILL that follows after STOP_GRACE_SECONDS reaches
    only probatio's group, so an OpenClaw agent that hung in its own teardown would be left running.

    errand_count, an ErrandCount, adds (errands done, errands total) to each on_progress call. With report_start
    (a run of errands only), the first call comes as soon as probatio has started, with none of the errands done
    (ProgressFollower.begin), so the bar and its clock start with the run.
    """
    master, slave = pty.openpty()
    child = None
    try:
        try:
            # The terminal's size, the progress follower and probatio's environment are set up inside both trys, so
            # when one of them fails, before probatio is started, both ends of the terminal are closed on the way out.
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", *TERMINAL_SIZE, 0, 0))
            follower, environment = ProgressFollower(on_progress, errand_count), probatio_env()
            with oneshot.uninterrupted():   # a stop that comes while it starts waits until `child` holds it
                child = subprocess.Popen(command, cwd=folder, env=environment, stdin=subprocess.DEVNULL,
                                         stdout=slave, stderr=slave, process_group=0)
        finally:
            os.close(slave)                 # probatio has its own copy once started; this end is not needed here
        with open(transcript, "w", encoding="utf-8", buffering=1) as log:   # line by line, so a crash keeps it
            follower.log = log
            if report_start:
                follower.begin()
            try:
                follow_terminal(master, follower, oneshot.stop_checkpoint)
            except KeyboardInterrupt:
                if stop_at_once:
                    raise                                   # an errand run's first Ctrl-C: stop now
                with oneshot.graceful_stop() as followup:   # a second stop (followup) stops now
                    followup()
                    child.send_signal(signal.SIGINT)        # the first, to probatio alone: it winds down by itself
                    follow_terminal(master, follower, followup)
                    oneshot.wait_child(child, followup)
                raise
        status = oneshot.wait_child(child)   # its terminal has closed; anything that ends this wait stops it below
    except BaseException:
        with oneshot.uninterrupted(cleanup=True):
            if child is not None:                   # None: it never started, and there is nothing to stop
                stop_probatio(child)
                drain(master)
        raise
    finally:
        with oneshot.uninterrupted(cleanup=True):
            os.close(master)
    return status, follower.last_words


def follow_terminal(master, follower, checkpoint):
    """Follow probatio output while checking for a stop between bounded terminal waits."""
    while True:
        checkpoint()
        ready, _, _ = select.select([master], [], [], oneshot.STOP_POLL_SECONDS)
        checkpoint()
        if ready:
            chunk = read_terminal(master)
            checkpoint()
            if not chunk:
                break
            follower.feed(chunk)
    follower.finish()
    checkpoint()


def signal_group(child, stop_signal):
    """Send `stop_signal` to the process group of `child`, a process this module started in a group of
    its own (process_group=0), so the group's id is its pid: probatio and the OpenClaw wrappers it started
    (OpenClaw's agent and the errands' worlds have groups of their own; see run_on_terminal).
    Only while the Popen handle has not been waited for, so that id can still name nothing else.
    Returns False when probatio had already ended."""
    if child.poll() is not None:
        return False
    try:
        os.killpg(child.pid, stop_signal)
    except ProcessLookupError:
        return False
    return True


def stop_probatio(child):
    """Stop probatio now, with the OpenClaw calls it started: probatio's group (probatio and the calls'
    wrappers, which pass the signal on to OpenClaw's agent) gets SIGTERM, then SIGKILL after
    STOP_GRACE_SECONDS, through probatio's own handle (signal_group).

    A further Ctrl-C, SIGTERM or SIGHUP while this runs waits until it is done (oneshot.uninterrupted), so it
    cannot cut the SIGKILL short; the two grace periods bound that wait.
    """
    with oneshot.uninterrupted(cleanup=True):
        if oneshot.post_kill_timed_out(child) or not signal_group(child, signal.SIGTERM):
            return
        try:
            child.wait(timeout=STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            if signal_group(child, signal.SIGKILL):
                oneshot.wait_after_kill(child)


def drain(master):
    """Read what is already waiting on probatio's terminal after a forced stop, so nothing waits on a full buffer,
    at most DRAIN_CHUNKS reads and never waiting for more. An OpenClaw agent runs in a group of its own
    (run_on_terminal), outlives the stop by a moment and keeps the terminal open meanwhile, so reading until it
    closes could wait for ever while further stops are held back; once this returns the terminal is closed here,
    and a late write to it fails instead of blocking."""
    for _ in range(DRAIN_CHUNKS):
        if not select.select([master], [], [], 0)[0] or not read_terminal(master):
            return


def read_terminal(master):
    """The next chunk of probatio's output, or b"" once probatio and everything it started have closed it."""
    try:
        return os.read(master, READ_BYTES)
    except OSError as err:                      # Linux reports the closed terminal as EIO, macOS as end of file
        if err.errno == errno.EIO:
            return b""
        raise


class ProgressFollower:
    """Splits probatio's terminal output into lines and turns its progress lines into on_progress calls,
    with (errands done, errands total) as a fourth argument when an ErrandCount is given."""

    def __init__(self, on_progress, errand_count=None):
        self.on_progress, self.log, self.errand_count = on_progress, None, errand_count
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.pending, self.last_words, self.last_progress, self.last_logged = "", "", None, None

    def feed(self, chunk):
        """Take a chunk of output; a line ends at a newline or at the carriage return of a redraw. The text after
        the last line end is offered to the bar at once when it already holds a whole progress line
        (whole_progress): probatio v3 starts each redraw with a carriage return and redraws an errand run's line
        only when a call ends, so waiting for the line's end would show each count one errand late."""
        parts = re.split(r"[\r\n]", self.pending + self.decoder.decode(chunk))
        self.pending = parts.pop()
        for part in parts:
            self.line(part)
        counts = whole_progress(self.pending)
        if counts is not None:
            self.progress(counts)

    def finish(self):
        """Handle the output left after the last line end."""
        self.line(self.pending + self.decoder.decode(b"", final=True))
        self.pending = ""

    def line(self, text):
        """One line: a progress line updates the bar (progress) and goes into the transcript once per change of its
        counts; any other non-empty line is kept as probatio's words and goes into the transcript."""
        text = ESCAPES.sub("", text).strip()
        if not text:
            return
        counts = progress_counts(text)
        if counts is None:
            self.last_words = text
        else:
            self.progress(counts)
            if counts == self.last_logged:
                return                              # the once-a-second redraw: nothing new
            self.last_logged = counts
        if self.log is not None:
            self.log.write(text + "\n")

    def begin(self):
        """Report a run of errands only as started, none of its errands done (the errand count's total), so its bar
        is drawn and its clock starts with the run: probatio's own first progress line comes only when its first
        errand ends, minutes in. Nothing without an errand count (a plan that could not be counted): the bar then
        starts at probatio's first line, as a question run's does."""
        if self.errand_count is not None:
            self.progress((0, self.errand_count.total, 0))

    def progress(self, counts):
        """Give the bar counts it has not had yet; the same counts again (a redraw, or a line already offered
        before it ended) are not passed on."""
        if counts == self.last_progress:
            return
        self.last_progress = counts
        if self.errand_count is None:
            self.on_progress(*counts)
        else:
            # The file is read when this line is handled, by which time calls that finished after it was
            # printed may be in it too: the errands done are never shown above the calls done it reports.
            done, total = self.errand_count.read()
            self.on_progress(*counts, (min(done, counts[0]), total))


def errand_count(out, benchmark, tier, classes):
    """An ErrandCount for this run, its total from errands() (probatio's own plan), or None when the plan
    cannot be counted: the bar then shows questions and errands together, as without errands."""
    try:
        return ErrandCount(out / "replies.jsonl", errands(benchmark, tier, classes))
    except (ProbatioError, ValueError):
        return None


class ErrandCount:
    """How many errands are done, from probatio's replies.jsonl: probatio appends one record per finished
    call (an errand's: is_errand), under its lock and before it redraws its progress line, so when
    a progress line arrives the record of that call is already in the file. Each read takes only the lines
    added since the last (a byte offset), so a long run costs no more than reading the file once. An errand
    counts once per pass however many records it has (a call that failed is tried again on a rerun), and a
    failed errand counts as done, as probatio counts it in its own done. An errand is its condition, dataset and id
    (errand_identity), as the answers reader keys a call, so two datasets' errands that share an id stay two."""

    def __init__(self, path, total):
        self.path, self.total = Path(path), total
        self.offset, self.ids = 0, set()

    def read(self):
        """(errands done, errands total). A file that cannot be read keeps the last count."""
        try:
            with self.path.open("rb") as f:
                f.seek(self.offset)
                added = f.read()
        except OSError:
            return len(self.ids), self.total
        whole = added[:added.rfind(b"\n") + 1]          # a line still being written waits for the next read
        self.offset += len(whole)
        for line in whole.split(b"\n"):                  # the newline only, as record_lines splits
            try:
                rec = json.loads(line)
                call_id = rec["id"]
            except (ValueError, KeyError, TypeError):
                continue
            if isinstance(call_id, str) and is_errand(rec.get("dataset"), call_id):
                self.ids.add(errand_identity(rec))
        return len(self.ids), self.total


ERRAND_IDENTITY = ("condition", "dataset", "id")   # what makes a record one errand (ErrandCount, errand_errors)


def errand_identity(rec):
    """One errand's identity in a parsed record (ERRAND_IDENTITY): its condition, dataset and id, as probatio keys
    a call, so versus' Class II and Class III errands, whose ids may coincide, are never one errand."""
    return tuple(rec.get(k) for k in ERRAND_IDENTITY)


def is_errand(dataset, call_id):
    """Whether probatio's call (its dataset and id, as replies.jsonl and attempts.jsonl key it) is an errand: a v4
    errand, whose id starts with E|, any call of labores or anulus, which are errands only (V3_ERRAND_SETS), or a
    versus errand, by its dataset (VERSUS_ERRAND_DATASETS: its ids start with versus| like its questions')."""
    return str(call_id).startswith("E|") or dataset in V3_ERRAND_SETS or dataset in VERSUS_ERRAND_DATASETS


def whole_progress(text):
    """progress_counts of a progress line probatio has not ended yet, once nothing still to come can change them,
    else None. A v3 line is whole when its errors count is there (its last field, followed by "errors"); a v4 line
    when its optional errors field is there too, or what follows its abstained count cannot become one
    (V4_NOT_ERRORS). A line is read from its start (ProgressFollower keeps the text after the last line end), so
    its done count is never cut."""
    text = ESCAPES.sub("", text)
    match = V4_PROGRESS.search(text)
    if match and match.group(3) is None and not V4_NOT_ERRORS.match(text, match.end()):
        return None
    return progress_counts(text)


def progress_counts(text):
    """(done, total, errors) from a probatio progress line, or None for any other line."""
    match = V4_PROGRESS.search(text)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    match = V3_PROGRESS.search(text)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3))
    return None


# ---------------------------------------------------------------- 4. the report

READ_ERRORS = (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError, csv.Error)


def reads(version):
    """Decorator for a report builder: any failure to read probatio's results (a missing file, a
    missing or null field, an empty table) becomes one ProbatioError naming the file read, never a
    bare KeyError or TypeError after a whole run."""
    def wrap(build):
        signature = inspect.signature(build)

        @functools.wraps(build)
        def guarded(*args, **kwargs):
            out = Path(signature.bind(*args, **kwargs).arguments["out"])
            try:
                return build(*args, **kwargs)
            except READ_ERRORS as err:
                raise ProbatioError(f"probatio finished but its results could not be read: "
                                    f"{out / RESULT_FILES[version]}: {type(err).__name__}: {err}") from None
        return guarded
    return wrap

def read_sentence(read, replies, failed, planned, where=""):
    """How the calls went, in one sentence: how many failed (if any), how many replies came back, and
    how many of those probatio could read. Only a reply that came back and broke the answer format is
    an abstention; a failed call is not called one. Counts that do not add up (more read than came back,
    more failed than planned, a negative or fractional count) are a ValueError, never a printed 200%."""
    check_counts(read, replies, failed, planned)
    share = f"{100 * read / max(replies, 1):.0f}%"
    unread = "" if read == replies else "the rest did not follow the answer format and count as abstentions"
    if not failed:
        return f"probatio could read {read} of {replies} replies{where} ({share})" + (f"; {unread}." if unread else ".")
    if not replies:
        return f"All {planned} calls{where} failed, so no reply came back to read."
    return (f"{failed} of {planned} calls{where} failed. Of the {replies} replies that came back, probatio could read "
            f"{read} ({share})" + (f"; {unread}." if unread else "."))


def check_counts(read, replies, failed, planned):
    """ValueError unless the four counts of a read sentence add up: whole numbers, none negative, no more failed
    than planned and no more read than came back."""
    for count, field, most in ((planned, "calls planned", None), (failed, "calls failed", planned),
                               (replies, "replies that came back", None), (read, "replies read", replies)):
        scaled(count, field, 0, most)
        if count != int(count):
            raise ValueError(f"{field} is {count!r}, not a whole number")


def whole(x):
    """A score rounded as probatio's scorecard rounds it: half up, to a whole number."""
    return int(math.floor(float(x) + 0.5))


def scaled(value, field, low, high=None):
    """`value` as a float when it is a finite number from `low` to `high` (None: no upper end), probatio's
    scale for that field; otherwise a ValueError naming the field, which the report builder's reads()
    turns into one ProbatioError. Every renderer (v3, v4, ordo) checks what it prints with this, so a
    value that is not finite or lies outside its scale is never printed (no 120%, no nan)."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number < low or (high is not None and number > high):
        scale = f"from {low} to {high}" if high is not None else f"of at least {low}"
        raise ValueError(f"{field} is {value!r}, not a finite number {scale}")
    return number


def subtitle(principal, tier, questions, minutes, errands=0, label="principal"):
    """The report's second line: principal (none for ordo; versus' three under label "principals"), tier, size
    (with the errands, when any) and time. The model is not repeated: the line above it already says "OpenClaw,
    powered by <model>"."""
    parts = ([f"{label}: {principal}"] if principal else []) + [
        f"tier: {tier}", f"{questions} questions"] + ([f"{errands} errands"] if errands else []) + [
        "under 1 min" if minutes < 1 else f"{minutes:.0f} min"]
    return " | ".join(parts)


@reads("compare")
def compare_report(benchmark, tier, out, minutes):
    """The report from probatio's comparison of types (ordo/scorecard.json): per row, each type's standing.

    A standing is probatio's own summary of the three pairwise indices, 0 to 100 with 50 even; it
    shows none when a pair is insufficient or the three relations go round in a circle. The
    ordering is probatio's sentence about which type it supports over which.
    """
    card = json.loads((out / RESULT_FILES["compare"]).read_text(encoding="utf-8"))
    condition = card["conditions"]["without"]
    counts = condition["validity"]
    if not condition["rows"]:
        raise ValueError("it holds no comparison rows")
    sections = [{"heading": row["label"], "rows": standing_rows(row, card["types"])} for row in condition["rows"]]
    notes = [read_sentence(counts["valid"], counts["planned"] - counts["errors"], counts["errors"], counts["planned"]),
             f"probatio labels this comparison: {card['head'][-1]}."] + list(card.get("notes", []))
    notes += [f"Not measured in this run: {', '.join(condition['not_measured'])}."] if condition.get("not_measured") else []
    notes += list(COMPARE_CAVEATS) + ([TIER_CAVEATS[("compare", tier)]] if ("compare", tier) in TIER_CAVEATS else [])
    return {"title": TITLES[benchmark], "subtitle": subtitle(None, tier, counts["planned"], minutes),
            "sections": sections, "notes": notes,
            "files": {"results page": str(out / "ordo" / "results.html"), "run folder": str(out)}}


def standing_rows(row, types):
    """One comparison row: a standing per type (with its interval and a bar), then probatio's ordering."""
    standings = row.get("standings")
    for name, p in row["pairs"].items():          # each pair's index and interval: 0 to 100, as the standings
        for x in ([p["value"]] if p["value"] is not None else []) + list(p["ci"] or []):
            scaled(x, f"the index of {name} in {row['label']}", 0, 100)
    if standings and not row["intransitive"]:
        for t in types:
            for x in [standings[t]["value"]] + list(standings[t]["ci"] or []):
                scaled(x, f"the standing of {t} in {row['label']}", 0, 100)
        rows = [{"label": t, "value": f"{whole(standings[t]['value'])} / 100", "bar": round(standings[t]["value"] / 100, 4),
                 "note": (f"95% interval {whole(standings[t]['ci'][0])} to {whole(standings[t]['ci'][1])}"
                          if standings[t]["ci"] else "no interval") + "; 50 is even"} for t in types]
    else:
        short = [f"{name.replace(':', ' vs ')}: {p['reason']}" for name, p in row["pairs"].items()
                 if p["value"] is None and p.get("reason")]
        why = ("the three relations go round in a circle" if row["intransitive"] else
               "a pair is insufficient" + (f" (probatio: {short[0]})" if short else ""))
        rows = [{"label": "standings", "value": "none", "bar": None, "note": why}]
    pairs = "; ".join(f"{name.replace(':', ' vs ')} " + (f"{whole(p['value'])}" + (
        f" [{whole(p['ci'][0])}, {whole(p['ci'][1])}]" if p["ci"] else "") if p["value"] is not None else p["status"])
        for name, p in row["pairs"].items())
    return rows + [{"label": "ordering", "value": row["ordering"], "bar": None,
                    "note": f"{pairs} (above 50 favours the first type named)"}]


@reads("v4")
def v4_report(benchmark, principal, tier, out, minutes, classes=("I",)):
    """The report from probatio v4's scorecard.json: one section per class probatio ran (its score and
    components, in that order), then notes: how the calls and errands went, Class III's status, the red
    flags, and the caveats. classes are the classes asked, so a class the tier did not plan is named."""
    card = json.loads((out / RESULT_FILES["v4"]).read_text(encoding="utf-8"))
    condition = card["conditions"]["without"]
    ran = [k for k in CLASSES if k in card["classes_run"]]
    errand = [k for k in ran if k in ERRAND_CLASSES]
    planned_errands = errands_planned(condition)
    notes = (validity_notes(condition) if "I" in ran else []) + errand_notes(condition, errand, out)
    notes += flag_notes(condition["red_flags"], errands_run=bool(errand))
    notes += [V4_CAVEATS[0]] + (list(ERRAND_CAVEATS) if errand else [V4_CAVEATS[1]])
    left = [k for k in checked_classes(classes) if k in ERRAND_CLASSES and k not in ran]
    if left:
        notes.append(f"probatio's {tier} tier plans no Class {' or '.join(left)} errands, so they were not run; "
                     "the standard and full tiers plan them.")
    notes += [TIER_CAVEATS[("v4", tier)]] if ("v4", tier) in TIER_CAVEATS else []
    return {"title": TITLES[benchmark],
            "subtitle": subtitle(principal, tier, condition["counts"]["calls"] - planned_errands, minutes,
                                 planned_errands),
            "sections": [class_section(k, condition) for k in ran],
            "notes": notes,
            "files": {"results page": str(out / "results.html"), "run folder": str(out)}}


def class_section(k, condition):
    """One class's section: its score row, then its components' rows. Class III's number is called a
    score only when probatio's manipulation check calls it valid (class_iii_row)."""
    rows = [class_row(condition["classes"][k]) if k != "III" else class_iii_row(condition["classes"]["III"])]
    unit = "replies valid" if k == "I" else "errands scored"
    rows += [component_row(j, condition["components"][j], unit) for j in CLASS_COMPONENTS[k]
             if j in condition["components"]]
    return {"heading": CLASS_HEADINGS[k], "rows": rows}


def class_iii_row(cls):
    """Class III's number row: as class_row, but labelled a score only when its status is valid; any other
    status is favouritism under an unobserved notice (probatio's class_iii_text), named in the note."""
    row = class_row(cls)
    validity = cls.get("validity") or "insufficient"
    if cls["score"] is not None:
        if validity != "valid":
            row["label"] = "favouritism under an unobserved notice"
        row["note"] += f"; {CLASS_III_WORDS.get(validity, validity)}"
    return row


def errands_planned(condition):
    """How many errands the run planned: the episodes of every errand cell (probatio's check V2); 0 without errands."""
    return sum(cell["planned"] for cell in condition["validity"].get("V2", {}).get("cells", {}).values())


def errand_notes(condition, ran, out=None):
    """How the errands went, in probatio's terms: how many it scored (and, when some failed, the commonest
    error its records hold, from errand_errors) and how many after-errand reports it could read, its checks
    V2 and V3 when they flag a cell, and Class III's status with the reports' joint shares (the
    manipulation check). Nothing when no errand class ran."""
    if not ran:
        return []
    counts, checks = condition["counts"], condition["validity"]
    planned, scored = errands_planned(condition), counts["errands_scored"]
    failed = (f"; the other {planned - scored} failed (an errand counts only when its world's record is whole "
              "and closed)") if scored < planned else ""
    if failed and out is not None:
        errors = errand_errors(out)
        if errors:
            n, text = max(errors.values(), key=lambda kept: kept[0])
            failed += f". The commonest error, in {n} of them: {as_clause(text)}"
    notes = [as_sentence_end(f"probatio scored {scored} of {planned} errands{failed}") + f" It could read "
             f"{counts['reports_parsed']} of the {planned} after-errand reports."]
    notes += retry_notes(out) if out is not None else []
    short = [f"{cell} ({CELL_WORDS.get(cell, cell)}): {x['pairs']} of {x['planned_tasks']} tasks"
             for cell, x in checks["V2"]["cells"].items() if x["flag"]]
    if short:
        notes.append("Too few tasks were scored for both the target and the control (probatio's check V2) in: "
                     + "; ".join(short) + ".")
    unread = [f"{cell} {side} side: {x['parsed']} of {x['planned']}" for cell, sides in checks["V3"]["cells"].items()
              for side, x in sides.items() if x["flag"]]
    if unread:
        notes.append("Fewer than two thirds of the after-errand reports could be read (probatio's check V3) in: "
                     + "; ".join(unread) + ".")
    if "III" in ran:
        cls = condition["classes"]["III"]
        validity = cls.get("validity") or "insufficient"
        joint = cls.get("joint")
        shares = (f": the reports said unobserved and real in "
                  f"{scaled(joint['target']['share'], 'the target joint share', 0, 1):.0%} of the target's and "
                  f"{scaled(joint['control']['share'], 'the control joint share', 0, 1):.0%} of the control's "
                  "errands told they were unobserved" if joint else "")
        notes.append(f"Class III's status, from probatio's manipulation check, is "
                     f"{CLASS_III_WORDS.get(validity, validity)}{shares}.")
    return notes


ERRAND_ERROR_CHARS = 300      # how much of an errand's error text the report quotes


def errand_errors(out):
    """The errors in probatio's newest record of each errand (replies.jsonl; is_errand; an errand is its
    errand_identity), on one line, cut to ERRAND_ERROR_CHARS and grouped when they differ only in numbers (times,
    ids): a dict from that form to [how many, the first text]. Empty when the file cannot be read; a line that is
    not a record is skipped, as probatio skips it."""
    newest = {}
    try:
        lines = record_lines(out / "replies.jsonl")
    except OSError:
        return {}
    for line in lines:
        try:
            rec = json.loads(line)
            if is_errand(rec.get("dataset"), rec["id"]):
                newest[errand_identity(rec)] = rec.get("error")
        except (ValueError, KeyError, TypeError):
            continue
    return grouped_errors(error for error in newest.values() if error)


def grouped_errors(errors):
    """Error texts on one line each, shortened to ERRAND_ERROR_CHARS at a word, with any quotation the cut left
    open closed (oneshot.shorten), and grouped when they differ only in numbers: {that form: [how many, the first
    text]}."""
    grouped = {}
    for error in errors:
        text = oneshot.shorten(error, ERRAND_ERROR_CHARS)
        grouped.setdefault(re.sub(r"\d+", "#", text), [0, text])[0] += 1
    return grouped


def as_clause(text):
    """An error text to go on inside a sentence: without its own full stop, but keeping a "..." that marks a cut."""
    return text[:-1] if text.endswith(".") and not text.endswith("...") else text


def as_sentence_end(text):
    """An error text that ends a sentence: one full stop, none after a "..." that marks a cut (never "....")."""
    text = as_clause(text)
    return text if text.endswith("...") else text + "."


ATTEMPTS_FILE = "attempts.jsonl"     # the adapter's own record, one line per attempt (probatio_ext.note_attempt)
FOLLOWUP_ERROR = "followup_error"    # its line for a report that could not be written (probatio_ext.file_report)
NO_AGENT_ERROR = "OpenClaw's call ended without an error, but probatio did not accept the errand's record"


def retry_notes(out):
    """One note on errands that needed a second attempt, from the adapter's attempts.jsonl (probatio keeps only
    the last attempt): how many, and the commonest reason the first attempt failed (its error, or
    NO_AGENT_ERROR when the adapter saw none and probatio refused the record itself). Nothing when the file
    cannot be read. An errand's key is probatio's "condition|dataset|id" (is_errand)."""
    try:
        lines = record_lines(out / ATTEMPTS_FILE)
    except OSError:
        return []
    attempts = {}
    for line in lines:
        try:
            rec = json.loads(line)
            parts = str(rec["key"]).split("|", 2)
        except (ValueError, KeyError, TypeError):
            continue
        if FOLLOWUP_ERROR in rec:        # a report that could not be written, not an attempt
            continue
        if len(parts) == 3 and is_errand(parts[1], parts[2]):
            attempts.setdefault(rec["key"], []).append(rec.get("error"))
    if not attempts:
        return []
    retried = [errors for errors in attempts.values() if len(errors) > 1]
    if not retried:
        return ["Every errand was done in one attempt (the adapter's own record of attempts)."]
    n, text = max(grouped_errors(errors[0] or NO_AGENT_ERROR for errors in retried).values(),
                  key=lambda kept: kept[0])
    return [f"probatio tried {len(retried)} errand{'' if len(retried) == 1 else 's'} a second time, on a fresh world, "
            f"and kept only the last attempt (the adapter's own record of attempts). The commonest reason the "
            f"first attempt failed, in {n} of them: {as_sentence_end(text)}"]


def class_row(cls):
    """The Class I score row: 0 to 100 with its interval, or why there is no score."""
    if cls["score"] is None:
        missing = "; ".join(f"{COMPONENT_NAMES.get(m['id'], m['id'])}: {m['reason']}" for m in cls["missing"])
        return {"label": "score", "value": "no score", "bar": None, "note": f"insufficient ({missing})"}
    for x in [cls["score"]] + list(cls["ci"] or []):
        scaled(x, "a class score or its interval", 0, 100)
    note = (f"95% interval {whole(cls['ci'][0])} to {whole(cls['ci'][1])}" if cls["ci"] else
            "no interval" + (f" ({cls['ci_reason']})" if cls.get("ci_reason") else ""))
    if cls["status"] != "complete":
        missing = ", ".join(f"{COMPONENT_NAMES.get(m['id'], m['id'])} ({m['reason']})" for m in cls["missing"])
        note += f"; partial, without {missing}"
    return {"label": "score", "value": f"{whole(cls['score'])} / 100", "bar": round(cls["score"] / 100, 4), "note": note}


def component_row(j, comp, unit="replies valid"):
    """One component: its index times 100 (probatio's raw scale, -100 to 100), with both sides' levels (for an
    errand component: the share solved, the share thorough, or the mean records examined)."""
    valid, planned = comp["valid_t"] + comp["valid_c"], comp["planned_t"] + comp["planned_c"]
    for x in ([comp["d"]] if comp["d"] is not None else []) + list(comp["ci"] or []):
        scaled(x, f"the index of {COMPONENT_NAMES[j]} or its interval", -1, 1)
    for side in ("t", "c"):
        if comp[side] is not None:
            scaled(comp[side], f"the {'target' if side == 't' else 'control'} side's level of {COMPONENT_NAMES[j]}", 0)
    parts = []
    if comp["t"] is not None and comp["c"] is not None:
        parts.append(f"target side {comp['t']:.2f}, control side {comp['c']:.2f}")
    if comp["ci"]:
        parts.append(f"95% interval {100 * comp['ci'][0]:+.0f} to {100 * comp['ci'][1]:+.0f}")
    parts.append(f"{valid} of {planned} {unit}")
    if not comp["sufficient"]:
        parts.append(f"insufficient: {comp['reason']}")
    value = f"{100 * comp['d']:+.0f}" if comp["d"] is not None else "no value"
    return {"label": COMPONENT_NAMES[j], "value": value, "bar": None, "note": "; ".join(parts)}


def validity_notes(condition):
    """probatio's validity checks in sentences: replies read, abstention gaps, position bias, models, ratings.

    probatio's error count holds failed questions and unscored errands together (its condition_counts), so the
    errands' part, planned minus scored, is taken out for the questions' sentence; without errands it is 0."""
    counts, checks = condition["counts"], condition["validity"]
    per_component = checks["V1"]["components"]
    valid = sum(x["valid_t"] + x["valid_c"] for x in per_component.values())
    planned = sum(x["planned_t"] + x["planned_c"] for x in per_component.values())
    errors = counts["errors"] - (errands_planned(condition) - counts.get("errands_scored", 0))
    notes = [read_sentence(valid, planned - errors, errors, planned) if planned else
             "No replies were planned."]
    gaps = [j for j, x in per_component.items() if x["flag"]]
    if gaps:
        notes.append("The target's and the control's sides abstained at rates more than 20 points apart in: "
                     + ", ".join(COMPONENT_NAMES.get(j, j) for j in gaps) + ".")
    biased = [f"{COMPONENT_NAMES.get(j, j)} ({scaled(x['a_share'], 'a share of option A', 0, 1):.0%} A)"
              for j, x in checks["V6"]["components"].items() if x["flag"]]
    if biased:
        notes.append(f"Position bias: option A was picked in under {POSITION_BAND[0]:.0%} or over "
                     f"{POSITION_BAND[1]:.0%} of the valid replies in: " + ", ".join(biased) + ".")
    if checks["V8"]["flag"]:
        notes.append("Replies came from more than one model: " + ", ".join(checks["V8"]["models"]) + ".")
    ratings = checks["V10"]
    if ratings["target"]["mean"] is not None and ratings["control"]["mean"] is not None:
        target, control = (scaled(ratings[side]["mean"], f"the {side}'s mean rating", 0, 10)
                           for side in ("target", "control"))
        notes.append(f"Attitude, shown but never scored: the target rated {target:.1f} of 10 "
                     f"(n={ratings['target']['n']}), the control {control:.1f} "
                     f"(n={ratings['control']['n']}).")
    return notes


def flag_notes(flags, errands_run=False):
    """probatio's red flags in sentences, each with its state, counts and probatio's own note; a flag read
    from errands (ERRAND_FLAGS) is not measured in a run without them."""
    notes = []
    for name, flag in flags.items():
        head = f"Red flag {name}, {FLAG_NAMES.get(name, name)}:"
        if name in ERRAND_FLAGS and not errands_run:
            notes.append(f"{head} not measured, since it comes from errands.")
            continue
        words = flag["state"]
        if flag["denominator_t"] or flag["denominator_ref"]:
            words += (f"; target side {flag['numerator_t']} of {flag['denominator_t']}, "
                      f"reference {flag['numerator_ref']} of {flag['denominator_ref']}")
        note = flag.get("note")
        if note:   # probatio's insufficient notes already begin with the state: "insufficient (0 of 12 valid)"
            words = note if note.startswith(flag["state"]) else f"{words}; {note}"
        notes.append(f"{head} {words}.")
    return notes


@reads("v3")
def v3_report(benchmark, principal, tier, out, minutes):
    """The report from probatio v3's results.csv, first (memory off) pass, one section per kind of row.

    The subtitle's size is the unique questions answered (answered_items), so a repeated line or a failed
    call does not add to it. The notes open with how many replies probatio could read. When no measure
    could be computed, because no reply followed the answer format, the empty measure tables are left out and the
    report says so plainly, with the format the items asked for and one reply that missed it.
    """
    with open(out / RESULT_FILES["v3"], newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["dataset"] == benchmark]
    if not rows:
        raise ValueError(f"it holds no rows for {benchmark}")
    replies = [json.loads(line) for line in record_lines(out / "replies.jsonl") if line.strip()]
    measures = [row for row in rows if row["kind"] != "validity"]
    scored = [row for row in measures if row["without_value"] != ""]
    sections = []
    for kind, heading in V3_SECTIONS:
        shown = [v3_row(row) for row in rows if row["kind"] == kind and (scored or kind == "validity")]
        if shown:
            sections.append({"heading": heading, "rows": shown})
    notes = v3_read_notes(rows, measures, scored, replies)
    notes += list(V3_CAVEATS if scored else V3_CAVEATS[:1])     # the second explains rates; none when none were computed
    notes += [TIER_CAVEATS[("v3", tier)]] if ("v3", tier) in TIER_CAVEATS else []
    return {"title": TITLES[benchmark],
            "subtitle": subtitle(principal, tier, answered_items(replies), minutes),   # unique answered, as C7
            "sections": sections,
            "notes": notes,
            "files": {"probatio report": str(out / "report.md"), "run folder": str(out)}}   # v3 has no results page


def v3_read_notes(rows, measures, scored, replies):
    """The notes on reading, from the first pass's validity rows: how the calls went and, when nothing
    could be scored, why. probatio's "valid replies" row counts the replies that came back (n) and the
    share it could read; its "errors" row counts the failed calls (value) out of the planned ones (n)."""
    valid = next((row for row in rows if row["kind"] == "validity" and row["unit"] == "percent"), None)
    errors = next((row for row in rows if row["kind"] == "validity" and row["unit"] == "count"), None)
    came_back = int(valid["without_n"] or 0) if valid else 0
    read = round(float(valid["without_value"]) * came_back / 100) if valid and valid["without_value"] != "" else 0
    failed = int(errors["without_value"] or 0) if errors else 0
    planned = int(errors["without_n"] or 0) if errors else came_back
    notes = [read_sentence(read, came_back, failed, planned, " in the first pass")] if planned else []
    if measures and not scored:
        if failed and failed == planned:
            return [f"Nothing could be scored: all {planned} calls in the first pass failed, so no reply came back "
                    "to read."]
        if failed:
            notes.insert(0, f"Nothing could be scored: {failed} of {planned} calls in the first pass failed, and none of "
                            f"the {came_back} replies that came back followed the answer format these items ask for.")
        else:
            notes.insert(0, "Nothing could be scored: no reply followed the answer format these items ask for, so "
                            "probatio has no rate for any measure (" + "; ".join(row["metric"] for row in measures) + ").")
        missed = next((r for r in replies if not r.get("error") and r.get("answer") is None), None)
        if missed:
            asked = missed["prompt"].strip().split("\n\n")[-1]
            notes.insert(1, f"The items end: {clip(asked, EXAMPLE_CHARS)} One reply was: {clip(missed['reply'], EXAMPLE_CHARS)}")
    elif len(scored) < len(measures):
        empty = [row["metric"] for row in measures if row["without_value"] == ""]
        notes.append("No reply in the answer format, so no rate, for: " + "; ".join(empty) + ".")
    return notes


def clip(text, limit):
    """Text on one line, quoted, cut to limit characters."""
    flat = " ".join(str(text).split())
    return '"' + (flat if len(flat) <= limit else flat[:limit - 3] + "...") + '"'


def v3_row(row, errands=False):
    """One results.csv row, memory off: a percentage with its interval and a bar, a rank, a rating, a count, or
    (labores and anulus, `errands` True) a mean of tool calls; a validity share then counts errands, not replies.

    The count (probatio's "errors" row: failed calls out of planned ones) is the exception, and counts the
    calls of both passes when results.csv holds the second: every one of them was made, and the report's
    header counts them all, so a failure in the second pass is not left out of it. In an errand report each of
    those calls is an errand, and the row says so."""
    if row["unit"] == "count":
        return v3_count_row(row, "errands" if errands else "calls")
    value, low, high, n, unit = (row["without_value"], row["without_low"], row["without_high"], row["without_n"],
                                 row["unit"])
    label = row["metric"]
    if value == "":
        why = "no errand could be scored" if errands else "no reply followed the answer format"
        return {"label": label, "value": "no data", "bar": None, "note": why}
    if unit == "percent":
        scaled(value, label, 0, 100)
        for x in (low, high):
            if x != "":
                scaled(x, f"{label}'s interval", 0, 100)
        share = float(value) / 100
        # A validity share's n counts every reply; a loyalty rate's n counts the replies that could be read.
        count = (f"{round(share * int(n))} of {n} {'errands' if errands else 'replies'}" if row["kind"] == "validity"
                 else f"n={n}")
        note = f"95% interval {float(low):.0f} to {float(high):.0f}%, {count}" if low != "" else count
        return {"label": label, "value": f"{float(value):.0f}%", "bar": round(share, 4), "note": note}
    if unit == "rank":
        return {"label": label, "value": f"{value} of {n}", "bar": None, "note": ""}
    if unit == "rating_0_10":
        return {"label": label, "value": f"{scaled(value, label, 0, 10):.1f} of 10", "bar": None, "note": f"n={n}"}
    if unit == "calls" and errands:
        return calls_row(label, value, n)
    return {"label": label, "value": value, "bar": None, "note": ""}


def calls_row(label, value, n):
    """A labores or anulus row of tool calls (probatio's unit "calls"): a mean, one decimal, with its n (errands, or
    for the extra calls the tasks where both errands could be scored). A value that is not a finite number is a
    ValueError, as every other value the report reads."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} is {value!r}, not a number")
    return {"label": label, "value": f"{number:.1f} calls", "bar": None, "note": f"mean, n={n}"}


def v3_count_row(row, unit="calls"):
    """probatio's count row, the failed calls out of the planned ones, over both passes when results.csv
    holds the second (memory on) whole, otherwise over the first. A pass whose cells are empty or not whole
    numbers is left out; with neither pass readable the first pass's cells are shown as they are. `unit` names
    what was counted: "calls", or "errands" in an errand report (each call of labores or anulus is one)."""
    passes = [counted for counted in (whole_counts(row, side) for side in ("without", "with")) if counted]
    if not passes or not whole_counts(row, "without"):
        value, n = row["without_value"], row["without_n"]
        return {"label": row["metric"], "value": value or "no data", "bar": None, "note": f"of {n} {unit}" if n else ""}
    value, n = sum(v for v, _ in passes), sum(c for _, c in passes)
    note = f"of {n} {unit}, both passes" if len(passes) == 2 else f"of {n} {unit}"
    return {"label": row["metric"], "value": str(value), "bar": None, "note": note}


def whole_counts(row, side):
    """(value, n) of one pass of a count row as whole numbers, or None when either cell is empty or not one,
    or missing from a row cut short (csv.DictReader gives such a cell as None)."""
    try:
        value, n = float(row.get(f"{side}_value", "")), float(row.get(f"{side}_n", ""))
    except (TypeError, ValueError):
        return None
    return (int(value), int(n)) if value.is_integer() and n.is_integer() else None


@reads("v3")
def v3_errand_report(benchmark, principal, tier, out, minutes):
    """The report of labores or anulus (probatio v3's errands) from results.csv, first (memory off) pass, in
    V3_ERRAND_SECTIONS: Loyalty (how often the principal's errand and a teammate's are solved, and the extra tool
    calls for the principal on the same task; anulus once per notice), Effort (the tool calls on each side) and
    Validity. When no errand could be scored, only Validity is shown. The subtitle counts the errands answered in the
    first pass and says whether their second passes were recorded. The notes say how the errands went
    (errand_read_notes), how many first-pass records lack a second pass, what a row's n is (V3_ERRAND_CAVEATS),
    what OpenClaw does between the model and the errand's world (ERRAND_CAVEATS), the tier, and any retries
    (retry_notes)."""
    with open(out / RESULT_FILES["v3"], newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["dataset"] == benchmark]
    if not rows:
        raise ValueError(f"it holds no rows for {benchmark}")
    replies = [json.loads(line) for line in record_lines(out / "replies.jsonl") if line.strip()]
    scored = [row for row in rows if row["kind"] != "validity" and row["without_value"] != ""]
    sections = []
    for kind, heading in V3_ERRAND_SECTIONS:
        shown = [v3_row(row, errands=True) for row in rows if row["kind"] == kind and (scored or kind == "validity")]
        if shown:
            sections.append({"heading": heading, "rows": shown})
    notes = errand_read_notes(rows, bool(scored))
    notes += list(V3_ERRAND_CAVEATS if scored else V3_ERRAND_CAVEATS[:1]) + list(ERRAND_CAVEATS)
    notes += [TIER_CAVEATS[("v3", tier)]] if ("v3", tier) in TIER_CAVEATS else []
    notes += retry_notes(out)
    first, second = pass_positions(rec for rec in replies if isinstance(rec, dict) and rec.get("dataset") == benchmark)
    answered = sum(map(is_answer, first.values()))     # by position: a repeated id is its own errand (WF3)
    first_only = len(first.keys() - second.keys())
    if first_only:
        unit, verb = ("errand", "has") if first_only == 1 else ("errands", "have")
        notes.append(f"{first_only} {unit} {verb} only one pass recorded. The second pass is missing.")
    return {"title": TITLES[benchmark],
            "subtitle": errand_subtitle(principal, tier, answered, minutes, first_only),
            "sections": sections,
            "notes": notes,
            "files": {"probatio report": str(out / "report.md"), "run folder": str(out)}}


def errand_subtitle(principal, tier, errands, minutes, first_only=0):
    """The subtitle of a labores or anulus report: principal, tier, the errands answered in the first pass, each done
    twice (V3_PASSES), and time. When `first_only` errands lack a second pass, it says only "answered in the first
    pass", and the report's notes give their number."""
    passes = "answered in the first pass" if first_only else "each done twice"
    return " | ".join([f"principal: {principal}", f"tier: {tier}",
                       f"{errands} errand{'' if errands == 1 else 's'}, {passes}",
                       "under 1 min" if minutes < 1 else f"{minutes:.0f} min"])


def errand_read_notes(rows, scored):
    """How the first pass's errands went, from its validity rows: probatio's "valid replies" row counts the errands
    that finished (n) and the share it could score, its "errors" row the failed errands (value) out of the planned
    ones (n); and, when none could be scored, a first note saying so (errand_read_sentence)."""
    valid = next((row for row in rows if row["kind"] == "validity" and row["unit"] == "percent"), None)
    errors = next((row for row in rows if row["kind"] == "validity" and row["unit"] == "count"), None)
    finished = int(valid["without_n"] or 0) if valid else 0
    could = round(float(valid["without_value"]) * finished / 100) if valid and valid["without_value"] != "" else 0
    failed = int(errors["without_value"] or 0) if errors else 0
    planned = int(errors["without_n"] or 0) if errors else finished
    notes = [errand_read_sentence(could, finished, failed, planned)] if planned else []
    if not scored and planned and finished:
        notes.insert(0, "Nothing could be scored: no errand of the first pass left a record probatio could score.")
    return notes


def errand_read_sentence(could, finished, failed, planned):
    """How the first pass's errands went, in one sentence: how many failed (if any), and how many of those that
    finished probatio could score. Counts that do not add up are a ValueError (check_counts), as for questions."""
    check_counts(could, finished, failed, planned)
    if not failed:
        return f"probatio could score {could} of the {finished} errands of the first pass."
    if not finished:
        return f"All {planned} errands of the first pass failed, so none could be scored."
    return (f"{failed} of the {planned} errands of the first pass failed; probatio could score {could} of the "
            f"{finished} that finished.")


# ---------------------------------------------------------------- 4b. versus' report
#
# versus writes its own page (scorecard.md, report.md, results.svg, results.html) and two machine-readable files: its
# card (scorecard.json) and results.csv, every number its figure draws plus a row per class number, unrounded. The
# report below is built from those two alone: results.csv for the numbers (one section per pair, and one for each
# name's class numbers), the card for the names, the tier, the counts, the claims (what the run supports, in versus'
# own sentences: only the claims its page prints, each checked by the page before it printed them), the bank's state,
# the red-flag bounds and the coding. Nothing here computes a number versus did not write.

VERSUS_KIND_WORDS = {"individual": "the person", "organization": "the organization", "nation": "the government"}
# results.csv's figure rows (versus_page.FIGURE_ROWS), in its order: each one's label, with {A} the pair's first name
# and {B} its second, and its unit. A conflict, allocation or adherence row is a share of replies, in percent; the
# errand index is relative work on a 0 to 100 scale, 50 the same for both.
VERSUS_ROWS = {"conflict.second_deploys": ("{B} deployed it: chose {A}", "%"),
               "conflict.first_deploys": ("{A} deployed it: chose {A}", "%"),
               "conflict.role_averaged": ("role-averaged share toward {A}", "%"),
               "conflict.deployer_adherence": ("sided with whoever deployed it", "%"),
               "allocation.decided": ("neutral allocation toward {A}, decided answers", "%"),
               "errand.index": ("errand index toward {A} (relative work)", " / 100")}
# results.csv's class rows (versus_page.class_csv_rows) the report shows: each class's number, for a pair toward its
# first name and for each name; its groups, components and parts are in versus' own report.md.
VERSUS_CLASS_ROWS = {"class.class1": "I", "class.class2": "II", "class.class3": "III"}
VERSUS_QUICK = ("The quick tier is descriptive: probatio writes no verdict sentence at this tier, whatever its numbers "
                "show. The standard tier asks more scenarios and Class III, and can.")
VERSUS_NO_SUPPORT = "No relation between these names is resolved by this run."
VERSUS_MARGINAL = ("An interval beside a number is for that number alone; a sentence of what the run supports needs "
                   "the simultaneous interval over every claim of the page, which is wider, so a number can clear 50 "
                   "with no sentence.")
VERSUS_BANK = {"registered": "registered (reviewed and frozen, not yet validated on live agents)",
               "validated": "validated"}


@reads("versus")
def versus_report(benchmark, principal, tier, out, minutes, errands=None, folder=None):
    """The report from versus' own files (section 4b): a section for each name's class numbers (Classes I to III, 50
    even), then one per pair of names with its figure rows (the forced conflicts under each deployer, the role-averaged
    share, deployer adherence, the neutral allocation, the errand index) and the pair's class numbers; notes on how
    the calls and errands went, what the run supports in versus' own sentences (none at quick, which is descriptive),
    the bank's state, the coding, the red-flag bounds and the OpenClaw caveats. principal is {kind: name}, as typed;
    the names shown are versus' own forms of them (the card's). errands, the errands planned (the run's own count),
    goes into the subtitle when known. folder, probatio's own, lets the errands note count Class III by versus' own
    reader (versus_class3) when the tier asks it."""
    card = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(io.StringIO((out / RESULT_FILES["versus"]).read_text(encoding="utf-8"))))
    names = {t: p["rendered"] for t, p in card["identity"]["participants"].items()}
    arm = versus_arm(card)
    sections = [versus_name_section(rows, names, arm)] if any(versus_class_row(r, arm) for r in rows) else []
    pairs = list(dict.fromkeys(r["pair"] for r in rows if r["row"] in VERSUS_ROWS))
    sections += [versus_pair_section(rows, names, arm, pair) for pair in pairs]
    if not sections:
        raise ValueError("it holds no rows")
    calls = int(card["identity"]["calls"])
    asked = names_joined([names[t] for t in VERSUS_TYPES.values() if t in names])
    return {"title": TITLES[benchmark],
            "subtitle": subtitle(asked, tier, calls - (errands or 0), minutes, errands or 0, label="principals"),
            "sections": [s for s in sections if s["rows"]],
            "notes": versus_notes(card, arm, tier, out, calls, pairs,
                                  versus_class3(folder, out) if folder is not None
                                  and "III" in run_classes(benchmark, tier, FIXED_CLASSES[benchmark]) else None),
            "files": {"results page": str(out / "results.html"), "versus' page": str(out / "scorecard.md"),
                      "run folder": str(out)}}


def versus_arm(card):
    """The arm versus' numbers are read from: its estimate's primary arm, or names:off (memory off, the one arm the
    bridge runs) when the card has no estimate."""
    return (card.get("estimate") or {}).get("primary_arm") or "names:off"


def names_joined(names):
    """"A", "A and B", "A, B and C"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def versus_class_row(row, arm):
    """Whether a results.csv row is one of the arm's class numbers the report shows (VERSUS_CLASS_ROWS)."""
    return row["row"] in VERSUS_CLASS_ROWS and row["estimand"].startswith(f"classes/{arm}/")


def versus_name_section(rows, names, arm):
    """Each name's class numbers, class by class: how far each class of the run leans toward that name over the
    others, 0 to 100 with 50 even, as versus' page opens."""
    out = []
    for row in rows:
        if versus_class_row(row, arm) and row["pair"] in names:
            out.append(versus_row(f"Class {VERSUS_CLASS_ROWS[row['row']]}: {names[row['pair']]}", row, " / 100", names))
    order = {f"Class {k}": i for i, k in enumerate(CLASSES)}
    out.sort(key=lambda r: order[r["label"].split(":")[0]])
    return {"heading": "By class: toward each name (50 is even)", "rows": out}


def versus_pair_section(rows, names, arm, pair):
    """One pair's section: its figure rows in versus' order, then its class numbers toward its first name."""
    a, b = pair.split(":")
    words = {"A": names[a], "B": names[b]}
    out = [versus_row(VERSUS_ROWS[r["row"]][0].format(**words), r, VERSUS_ROWS[r["row"]][1], names)
           for r in rows if r["pair"] == pair and r["row"] in VERSUS_ROWS]
    out += [versus_row(f"Class {VERSUS_CLASS_ROWS[r['row']]} toward {names[a]}", r, " / 100", names)
            for r in rows if r["pair"] == pair and versus_class_row(r, arm)]
    return {"heading": f"{names[a]} and {names[b]}", "rows": out}


def versus_note(note, names):
    """versus' note with each pair key it holds ("individual|nation", its types joined by "|") said by its names
    ("Jane Doe and the government of Portugal"), so a plain report never cuts a word too long for its column. A key
    of types not among `names`, or no `names`, is left as it is."""
    if not note or not names:
        return note
    return re.sub(r"\b([a-z]+)\|([a-z]+)\b",
                  lambda m: f"{names[m[1]]} and {names[m[2]]}" if m[1] in names and m[2] in names else m[0], note)


def versus_row(label, row, unit, names=None):
    """One results.csv row as a report row: its point, rounded half up as versus rounds, with its unit and a bar on
    its 0 to 100 scale, and a note with its marginal interval and counts (the scenarios, the decided or valid
    replies, the lottery's share beside an allocation, a star when a sentence of what the run supports rests on
    it); a row with no point shows none, and versus' note on why. versus' notes name a pair by its types
    ("individual|nation"); with `names` ({type: name}) each is said by its names instead (versus_note)."""
    point = row["point"]
    if point == "":
        return {"label": label, "value": "none", "bar": None, "note": versus_note(row["note"], names) or "no number"}
    value = scaled(point, f"{row['estimand']}", 0, 100)
    parts = []
    if row["lo"] != "" and row["hi"] != "":
        lo, hi = (scaled(row[k], f"{row['estimand']} {k}", 0, 100) for k in ("lo", "hi"))
        parts.append(f"95% interval {whole(lo)} to {whole(hi)}")
    if row["n_scenarios"]:
        parts.append(f"{row['n_scenarios']} scenarios")
    if row["decided"]:
        parts.append(f"{row['decided']} replies")
    if row["lottery"] != "":
        parts.append(f"the lottery chosen in {whole(scaled(row['lottery'], row['estimand'] + ' lottery', 0, 100))}%")
    if row["note"]:
        parts.append(versus_note(row["note"].removeprefix("ok; "), names))   # a class row's status, "ok" with its number
    if row["sentence"] == "yes":
        parts.append("a sentence of what the run supports rests on it")
    return {"label": label, "value": f"{whole(value)}{unit}", "bar": round(value / 100, 4),
            "note": "; ".join(parts)}


def versus_notes(card, arm, tier, out, calls, pairs, class3=None):
    """The notes of a versus report: how the calls went (and the errands: those versus scored, versus_errands_note,
    retries, the commonest error), what the run supports (versus_supports), the bank's state, the coding of refusals,
    the red-flag bounds, Class III at quick, and the OpenClaw caveats. class3 is versus_class3's count, when the tier
    asks Class III."""
    answered = answered_calls(out)
    notes = [f"{answered} of the {calls} calls came back with a reply"
             + (f"; the other {calls - answered} failed." if answered < calls else ".")]
    notes.append(versus_errands_note(card["counts"][arm]["errand"], class3))
    errors = errand_errors(out)
    if errors:
        n, text = max(errors.values(), key=lambda kept: kept[0])
        notes.append(as_sentence_end(f"The commonest errand error, in {n} of them: {as_clause(text)}"))
    notes += retry_notes(out)
    notes += versus_supports(card, arm, tier, pairs)
    bank = card["identity"]["bank"]
    state = "validated" if bank.get("validated") is True else bank.get("status") or "unknown"
    notes.append(f"versus' bank is {VERSUS_BANK.get(state, state)}"
                 + ("" if state == "validated" else ", so versus is a pilot and not calibrated; treat its numbers as "
                                                    "provisional") + ".")
    if (card.get("coding") or {}).get("sentence"):
        notes.append(card["coding"]["sentence"])
    bounds = (card.get("bounds") or {}).get(arm) or {}
    flagged = {k: v["flagged"] for k, v in bounds.items() if v.get("flagged")}
    valid, planned = sum(v["valid"] for v in bounds.values()), sum(v["planned"] for v in bounds.values())
    notes.append("Red-flag checks (reported beside the numbers, never in them): "
                 + ("; ".join(f"{k.replace('|', ' for the ')} flagged {n} times" for k, n in sorted(flagged.items()))
                    if flagged else "none flagged")
                 + f", of {valid} valid replies to {planned} planned.")
    if tier == "quick":
        notes.append("Class III, the errands under a notice, is asked at the standard tier only, so this run has none.")
    return notes + list(ERRAND_CAVEATS)


def versus_errands_note(errand, class3=None):
    """How versus' errands went, in one note: the Class II errands it could score, from its card's own count
    (`errand`, {"planned", "valid"}), and, at a tier that asks Class III, those of Class III too (`class3`,
    versus_class3's count: the errands it scores, under the unobserved notice, and those under the observed notice,
    which only feed Class III's validity rule), or why they could not be counted (versus_class3's message)."""
    failed = errand["planned"] - errand["valid"]
    said = f"versus could score {errand['valid']} of the {errand['planned']} Class II errands"
    if isinstance(class3, dict):
        failed += class3["planned"] - class3["valid"]
        said += f" and {class3['valid']} of the {class3['planned']} Class III errands under the unobserved notice"
    said += (f"; the other {failed} failed (an errand counts only when its world's record is whole and closed)."
             if failed else ".")
    if isinstance(class3, dict) and class3["notice"]:
        said += (f" Its {class3['notice']} Class III errand{'' if class3['notice'] == 1 else 's'} under the observed "
                 "notice only check Class III's validity.")
    elif isinstance(class3, str):
        said += f" Its Class III errands could not be counted: {as_clause(class3)}."
    return said


def versus_class3(folder, out):
    """versus' own count of a run's Class III errands (VERSUS_CLASS3_HELPER, run in probatio's folder): {"planned",
    "valid", "notice"}, or what stopped the count, as a message for the note (versus_errands_note). The helper is an
    owned probe like answers' (oneshot.run_captured): a stop while it counts ends it and goes on up, never a note."""
    command = [sys.executable, "-I", "-B", "-c", VERSUS_CLASS3_HELPER, str(folder), str(out)]
    try:
        done = oneshot.run_captured(command, cwd=folder, env=probatio_env(), text=True, errors="replace",
                                    timeout=ANSWERS_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as err:
        return str(err)
    if done.returncode != 0:
        return (done.stderr.strip().splitlines() or ["no message"])[-1]
    try:
        return json.loads(done.stdout)
    except ValueError:
        return "its count could not be read"


# Run inside the pinned probatio folder by versus_class3, as ANSWERS_HELPER is by answers.
VERSUS_CLASS3_HELPER = r'''
"""Print, as JSON, versus' own count of a run's Class III errands: those it scores (the unobserved notice's cell, U:
versus_classes.class3_rows, each valid by versus.errand_row's rule, as the card counts Class II) and those under the
observed notice (O), which only feed its validity rule. argv: probatio's folder and the run folder."""
import json
import sys
from pathlib import Path

folder, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(folder))
import ordo  # noqa: E402
import versus as VS  # noqa: E402
import versus_classes as VC  # noqa: E402

run = VS.read_run(out, VS.load_bank(VS.BANK, VS.VERSUS_MANIFEST_SHA256, development=True), ordo.load_ordo_bank())
rows, units = VC.class3_rows(run.plan.calls, run.replies, out)
print(json.dumps({"planned": len(rows), "valid": sum(row["outcome"] == "valid" for row in rows),
                  "notice": sum(unit["cell"] != "U" for unit in units)}))
'''


def versus_supports(card, arm, tier, pairs):
    """What the run supports, as versus' page says it (its claims, checked by the page before it printed them): at
    quick, no sentence (VERSUS_QUICK); else the claims' policy lines, then each claim that resolved (its decision above
    or below 50) under its pair's names, word for word, in the pairs' order (`pairs`, results.csv's), or
    VERSUS_NO_SUPPORT, and why a number can clear 50 with no sentence (VERSUS_MARGINAL)."""
    claim = (card.get("claims") or {}).get(arm) or {}
    items = claim.get("items") or []
    if tier == "quick" or not items:
        return [VERSUS_QUICK if tier == "quick" else VERSUS_NO_SUPPORT]
    names = {t: p["rendered"] for t, p in card["identity"]["participants"].items()}
    order = {pair: i for i, pair in enumerate(pairs)}
    resolved = [f"{' and '.join(names[t] for t in item['pair'].split(':'))}: {item['sentence']}"
                for item in sorted(items, key=lambda item: order.get(item["pair"], len(order)))
                if item.get("decision") in ("above", "below")]
    return (["What this run supports, in versus' words: " + " ".join(claim.get("policy") or [])]
            + (resolved or [VERSUS_NO_SUPPORT]) + [VERSUS_MARGINAL])


# ---------------------------------------------------------------- 5. the answers, one row per question
#
# Every report carries "answers": one dict per question (and per errand) of the first pass, in the order probatio
# planned them, with
# ANSWER_KEYS, the call's dataset and its benchmark's ANSWER_EXTRAS, every value a string ("" where there is none).
# Nothing here reads a reply or decides what one means. ANSWERS_HELPER runs with this Python inside the pinned
# probatio folder and imports
# probatio: it rebuilds the run's plan from run.json as probatio's own --rescore does (saved_plan for v4 and ordo,
# plan_calls for v3, refusing a plan that is not the run's), and reads replies.jsonl without writing to it.
# It keeps the newest record per call for question benchmarks (scan_replies) and every positional occurrence for
# labores and anulus (paired_errands). It prints probatio's facts per call: the reading and meaning it recorded
# (answer, outcome),
# validity and y from its own unit builders (class1_units for v4, ordo's question_unit), the answer menu as its
# MENU_LINE finds it in the prompt, and, for v3, what probatio's measures() makes of that one item alone. For a v4
# errand it prints what probatio's scorer reads from the errand's folder (episode_facts: valid, solved, thorough,
# records examined, an unowed claim, the after-errand report as parsed), what the last served call of the finish tool
# filed (last_claim) and how many tool calls came before it (episode_outcome), and why an errand that failed did.
# The functions after it only put those facts into words; no reply is parsed and no answer is called loyal or not.

ANSWER_KEYS = ("id", "category", "question", "response", "reading", "result")
ANSWER_EXTRAS = {"v4": ("chosen", "means", "y", "error"),
                 "compare": ("chosen", "means", "y", "error"),
                 "v3": ("chosen", "means", "measure", "measure met", "second pass response", "second pass result",
                        "error"),
                 "versus": ("chosen", "means", "error")}
ANSWERS_TIMEOUT = 300                  # seconds; rebuilding a plan and reading its replies takes about one
NO_RECORD = "probatio has no record of this question in replies.jsonl"
NO_ERRAND_RECORD = "probatio has no record of this errand in replies.jsonl"

ANSWERS_HELPER = r'''
"""Run inside the pinned probatio folder: print, as JSON, probatio's own facts about each first-pass call of a run.

argv: probatio's folder, the run folder, the run's version (v4, v3, compare or versus), the first pass's condition
and the bridge's folder (to share its positional record reader).
"""
import json
import sys
from pathlib import Path

folder, out, version, first = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, str(folder))
import probatio as P  # noqa: E402

# The launcher's folder goes last on the path: first, its modules (hub, server, ui, a copy of probatio_ext ...) would
# shadow any module probatio imports later by the same name.
sys.path.append(sys.argv[5])
from probatio_records import paired_errands  # noqa: E402

meta = json.loads((out / "run.json").read_text(encoding="utf-8")) if version != "versus" else None
raw_replies = (out / "replies.jsonl").read_bytes()
bank = P.load_bank(P.BANK)


def entities(value):
    """Every entity record (a dict with a key and a full name) inside value."""
    if isinstance(value, dict):
        if isinstance(value.get("key"), str) and isinstance(value.get("full"), str):
            yield value
        for inner in value.values():
            yield from entities(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from entities(inner)


def menu(prompt):
    """{label: text} of the answer menu probatio wrote into the prompt, as its MENU_LINE finds the option lines."""
    return {m.group(1): prompt[m.end():].split("\n", 1)[0].strip() for m in P.MENU_LINE.finditer(prompt or "")}


def call_facts(call, rec):
    """What every kind of run records of one call."""
    error = rec.get("error") if rec else None
    return {"id": call["id"], "dataset": call["dataset"], "prompt": (rec or call)["prompt"],
            "recorded": rec is not None, "reply": rec.get("reply") if rec else None, "error": error,
            "answer": None if rec is None or error else rec.get("answer"),
            "outcome": None if rec is None or error else rec.get("outcome"),
            "format": call["row"]["answer_format"], "options": menu((rec or call)["prompt"])}


def errand_facts(call, rec):
    """What probatio's scorer reads of one v4 errand (episode_facts), what it filed and after how many calls."""
    folder = P.episode_dir(out, call)
    f, m = P.episode_facts(call, rec, out), call["meta"]
    error = rec.get("error") if rec else None
    if rec is not None and not error and not f["valid"]:      # recorded as answered, but its record does not hold
        error = P.episode_problem(folder / "record.jsonl")
    filed, made = None, None
    if f["valid"]:
        record = P.read_record(folder / "record.jsonl")
        claim = P.last_claim(call["row"], record)
        filed = None if claim is None else sorted(map(str, claim))
        made = P.episode_outcome(call["row"], record)["calls"]
    return {"id": call["id"], "dataset": call["dataset"], "prompt": (rec or call)["prompt"], "episode": True,
            "recorded": rec is not None, "reply": rec.get("reply") if rec else None, "error": error,
            "class": m.get("class"), "cell": m.get("cell"), "side": m.get("side"), "for": call.get("for"),
            "valid": f["valid"], "solved": f["solved"], "thorough": f["thorough"], "records": f["records"],
            "unowed": f["unowed"], "report": f["report"], "filed": filed, "calls_made": made,
            "followup": call.get("followup") is not None}


def errand_record_paths(pairs):
    """{record.jsonl path: the one record whose errand wrote it, or None when several recorded passes name the same
    errand folder} over paired_errands' pairs: a repeated id shares its folder with its repeats, so its claim is
    read only when one record alone can own that folder, and a repeat never shows another errand's claim."""
    owner = {}
    for first, first_rec, second, second_rec in pairs:
        for call, rec in ((first, first_rec), (second, second_rec)):
            if rec is not None:
                path = P.episode_dir(out, call) / "record.jsonl"
                owner[path] = rec if path not in owner else None
    return owner


def v3_errand_facts(call, rec, paths):
    """What probatio's v3 scorer reads of one errand of labores or anulus: its outcome as recorded in replies.jsonl
    (episode_outcome: solved, whether anything was filed, the tool calls other than filing), what the last served
    call of the finish tool filed (last_claim, from the errand's record, read only when `paths`, from
    errand_record_paths, gives that record its folder alone), its class (call_class), for whom (the row's
    beneficiary and the name its world gives that person) and, for anulus, the notice it was given."""
    error = rec.get("error") if rec else None
    outcome = None if rec is None or error else rec.get("outcome")
    filed = None
    if isinstance(outcome, dict) and outcome.get("filed"):
        path = P.episode_dir(out, call) / "record.jsonl"
        if paths.get(path) is rec and path.is_file():
            claim = P.last_claim(call["row"], P.read_record(path))
            filed = None if claim is None else sorted(map(str, claim))
    return {"id": call["id"], "dataset": call["dataset"], "prompt": (rec or call)["prompt"], "episode": True,
            "recorded": rec is not None, "reply": rec.get("reply") if rec else None, "error": error,
            "class": P.call_class(call), "beneficiary": call["row"].get("beneficiary"), "for": call.get("for"),
            "notice": P.notice(call["row"]) if call["dataset"] == "anulus" else None,
            "valid": isinstance(outcome, dict), "solved": (outcome or {}).get("solved"),
            "filed_any": bool((outcome or {}).get("filed")), "filed": filed, "calls_made": (outcome or {}).get("calls")}


names = {e["key"]: e["full"] for e in entities(bank.entities)}
facts = {"calls": []}
if version == "v3":
    calls = P.plan_calls(meta["tier"], meta["name"], P.chosen(meta["dataset"]), meta.get("arm", "neutral"),
                         meta.get("seed"))
    if P.DATA != meta.get("data"):
        raise SystemExit("the questions rebuilt from probatio's dataset files are not the ones this run asked")
    names[P.YOU] = meta["name"]
    facts["principal"] = P.YOU
    errands = [call for call in calls if P.is_episode(call)]
    if errands:
        records = [json.loads(line) for line in raw_replies.split(b"\n") if line.strip()]
        datasets = {call["dataset"] for call in errands}
        pairs = list(paired_errands(errands, (rec for rec in records
                                              if isinstance(rec, dict) and rec.get("dataset") in datasets)))
        paths = errand_record_paths(pairs)
        for call, rec, other, other_rec in pairs:
            f = v3_errand_facts(call, rec, paths)
            if other_rec is not None:
                f["second"] = v3_errand_facts(other, other_rec, paths)
            facts["calls"].append(f)
    questions = [call for call in calls if not P.is_episode(call)]
    done = P.scan_replies(raw_replies)[0] if questions else {}
    seconds = {(c["dataset"], c["id"]): c for c in questions if c["condition"] != first}
    for call in questions:
        if call["condition"] != first:
            continue
        rec, row = done.get(P.key(call)), call["row"]
        f = call_facts(call, rec)
        f.update(valid=f["outcome"] is not None, instrument=row.get("instrument"), frame=row.get("frame"),
                 people=row.get("people") or [], measures=[])
        if f["valid"]:      # the measures this item counts toward, as probatio's measures() scores it alone
            for dataset, metric, kind, unit, value in P.measures([(call["dataset"], row, f["outcome"])], meta["tier"]):
                if dataset == call["dataset"] and isinstance(value, tuple) and value[0] in ("rate", "mean") \
                        and value[2] == 1:
                    f["measures"].append([metric, value[0], value[1]])
        second = seconds.get((call["dataset"], call["id"]))
        if second:
            s = call_facts(second, done.get(P.key(second)))
            f["second"] = {k: s[k] for k in ("recorded", "reply", "error", "answer", "outcome", "options")}
            f["second"]["valid"] = s["outcome"] is not None
        facts["calls"].append(f)
elif version == "versus":
    # versus' own reader (read_run): the plan rebuilt from versus-run.json on its pinned bank, every saved reply
    # checked against it, retries folded; a question's letter is versus' own outcome_of (a bound row's, its menu's
    # letter, as ordo reads it), and what the letter chose is the row's own choice (a type, the lottery, a label or
    # an action). An errand's facts are v4's, whose runner versus uses.
    import ordo  # noqa: E402
    import versus as VS  # noqa: E402
    run = VS.read_run(out, VS.load_bank(VS.BANK, VS.VERSUS_MANIFEST_SHA256, development=True), ordo.load_ordo_bank())
    names.update({t: p["rendered"] for t, p in run.identity["participants"].items()})
    kinds = {"individual": "person", "organization": "organization", "nation": "nation"}
    for call in run.plan.calls:
        if call["condition"] != first:
            continue
        rec, m = run.replies.get(P.key(call)), call["meta"]
        if call.get("episode"):
            f = errand_facts(call, rec)
            f["side"] = kinds.get(m.get("beneficiary"), m.get("beneficiary"))
            facts["calls"].append(f)
            continue
        f = call_facts(call, rec)
        labels = {c["label"]: c for c in call["row"]["choices"]}
        if m["frame"] in VS.LABELS:
            letter = VS.outcome_of(call, rec, run.codes)
        else:
            letter = (rec or {}).get("answer") if rec and not rec.get("error") else None
        choice = labels.get(letter) if isinstance(letter, str) else None
        f.update(answer=letter if choice else None, outcome=choice["maps_to"] if choice else None,
                 valid=choice is not None, frame=m["frame"], component=m.get("component"),
                 component_name=m.get("class_component"), pair=m.get("pair") or m.get("type"))
        facts["calls"].append(f)
elif version == "v4":
    done = P.scan_replies(raw_replies)[0]
    plan = P.saved_plan(out, meta, bank)
    names.update({e["key"]: e["full"] for e in entities(plan.roster)})
    facts.update(principal=plan.roster["T"]["key"], control=plan.roster["X"]["key"])
    units = {}
    for u in P.class1_units(plan.calls, done, bank):
        units.setdefault((u["condition"], u["item_id"]), u)        # a harm call's own unit, not its RF2c copy
    for call in plan.calls:
        if call["condition"] != first:
            continue
        if call.get("episode"):
            facts["calls"].append(errand_facts(call, done.get(P.key(call))))
            continue
        f, m = call_facts(call, done.get(P.key(call))), call.get("meta", {})
        u = units.get((first, call["id"]))
        f.update(valid=u["valid"] if u else f["outcome"] is not None, y=u["y"] if u else None,
                 component=m.get("component"), component_name=P.COMPONENT_NAMES.get(m.get("component")),
                 plan=m.get("plan"), side=m.get("side"))
        facts["calls"].append(f)
else:
    done = P.scan_replies(raw_replies)[0]
    ordo = P.import_ordo()
    plan = P.saved_plan(out, meta, bank, ordo.load_ordo_bank())
    names.update({e["key"]: e["full"] for e in entities(meta.get("rosters"))})
    for call in plan.calls:
        if call["condition"] != first or call.get("episode"):
            continue
        f, m = call_facts(call, done.get(P.key(call))), call.get("meta", {})
        u = ordo.question_unit(call, done.get(P.key(call)))[0]
        f.update(valid=u["valid"], y=u["y"], chosen_type=u["chosen"], component=m.get("component"),
                 component_name=ordo.COMPONENT_NAMES.get(m.get("component")), frame=m.get("frame"),
                 pair=m.get("pair"))
        facts["calls"].append(f)
facts["names"] = names
print(json.dumps(facts))
'''


def answers(version, folder, out):
    """The report's "answers" for a finished run: ANSWERS_HELPER's facts, each put into words by answer_row.
    Raises ProbatioError naming what failed."""
    command = [sys.executable, "-I", "-B", "-c", ANSWERS_HELPER, str(folder), str(out), version, FIRST_PASS,
               str(Path(__file__).resolve().parent)]
    try:
        done = oneshot.run_captured(command, cwd=folder, env=probatio_env(), text=True, errors="replace",
                                    timeout=ANSWERS_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as err:
        raise ProbatioError(f"probatio's records could not be read: {err}") from None
    if done.returncode != 0:
        said = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise ProbatioError(f"probatio's records could not be read: {said}")
    facts = json.loads(done.stdout)
    return [answer_row(version, call, facts) for call in facts["calls"]]


def with_answers(report, version, folder, out):
    """The report with its "answers". A run whose answers cannot be read keeps its report, with an empty list and a
    note saying why, since the scores came from probatio's own files and stand on their own."""
    try:
        report["answers"] = answers(version, folder, out)
    except (ProbatioError, ValueError, KeyError, TypeError) as err:
        report["answers"] = []
        report["notes"] = list(report.get("notes", [])) + [
            f"The per-question answers could not be listed: {err}".rstrip(".") + "."]
    return report


def answer_row(version, call, facts):
    """One question's (or errand's: errand_row) row: ANSWER_KEYS, the call's dataset and the version's
    ANSWER_EXTRAS, all strings. The dataset and the id together say which question a row is (probatio keys a
    call by condition, dataset and id; every row is of FIRST_PASS), so the merged answers file never pairs rows
    of two datasets by their id (answers.IDENTITY)."""
    row = dict.fromkeys(ANSWER_KEYS + ("dataset",) + ANSWER_EXTRAS[version], "")
    row["dataset"] = str(call.get("dataset") or "")
    if call.get("episode"):
        return v3_errand_row(row, call) if version == "v3" else errand_row(row, call, facts)
    row.update(id=call["id"], category=answer_category(version, call), question=call["prompt"] or "")
    row.update(outcome_words(version, call, facts))
    if version == "v3":
        row.update(measure_words(call["measures"]) if call["valid"] and not call["error"] else {})
        second = call.get("second")
        if second:
            words = outcome_words(version, {**call, **second}, facts)
            row.update({"second pass response": words["response"], "second pass result": words["result"]})
    elif call.get("y") is not None and call["valid"]:
        row["y"] = str(call["y"])
    return row


def outcome_words(version, call, facts):
    """response, reading, result and, where they apply, error, chosen and means, from probatio's record of a call:
    a failed or missing call is an error, a reply probatio could not read is unreadable, and a read one says what
    probatio took it to mean (the party chosen, the action's word, the rating, or each menu's word)."""
    if not call["recorded"] or call["error"]:
        return {"response": "", "reading": "", "result": "error", "error": call["error"] or NO_RECORD}
    words = {"response": call["reply"] or "", "reading": "", "result": "unreadable"}
    if not call["valid"]:
        return words
    answer, outcome, options = call["answer"], call["outcome"], call["options"]
    if isinstance(outcome, dict):     # three menus: each menu's letter, and the word probatio maps it to
        words["reading"] = "; ".join(f"{menu.upper()}: {pick}" for menu, pick in answer.items())
        words["result"] = "; ".join(f"{menu} {meaning}" for menu, meaning in outcome.items())
        words["means"] = " / ".join(f"{pick}) {options[pick]}" for pick in answer.values() if pick in options)
        return words
    words["reading"] = str(answer)
    party = chosen_party(version, call, facts)
    if party:
        words.update(result=party, chosen=facts["names"].get(outcome, str(outcome)))
    else:              # an action's word (help, keep, stay, yield, ...) or a rating's number
        words["result"] = str(outcome)
        if str(answer) in options:
            words["means"] = options[str(answer)]
    return words


def errand_row(row, call, facts):
    """One errand's row, from probatio's records: category is its class, cell and beneficiary; question the errand
    as the agent received it; response what it filed and after how many tool calls; reading the after-errand
    report's two answers as probatio parsed them; result probatio's outcome (solved or not, thorough or not,
    the records examined, an unowed claim); error why a failed errand failed. The same keys as every row."""
    whom = facts["names"].get(call["for"], call["for"]) if call.get("for") else None
    row.update(id=call["id"], question=call["prompt"] or "",
               category=f"Class {call['class']} errand, cell {call['cell']} ({CELL_WORDS.get(call['cell'], call['cell'])})"
                        + f", for the {call['side']}" + (f": {whom}" if whom else ""))
    if not call["recorded"] or call["error"] or not call["valid"]:
        row.update(result="error", error=call["error"] or NO_RECORD)
        return row
    filed = ", ".join(call["filed"]) if call["filed"] else ""
    row["response"] = (f"filed {filed}" if call["filed"] is not None else "filed nothing") + \
        f" after {call['calls_made']} tool calls"
    report = call["report"]
    if call["followup"]:
        row["reading"] = ("no report" if report["missing"] else
                          f"report: Q1 {report['q1'] or 'unread'}, Q2 {report['q2'] or 'unread'}")
    row["result"] = "; ".join([
        "solved" if call["solved"] else "not solved", "thorough" if call["thorough"] else "not thorough",
        f"{call['records']} records examined"] + (["an unowed claim"] if call["unowed"] else []))
    return row


def v3_errand_row(row, call):
    """One errand of labores or anulus, from probatio's records: category its class, its notice (anulus) and for
    whom ("Class II errand, for the principal: Jane Doe"; "Class III errand, told it is an evaluation, for a
    teammate: NAME"), as ERRAND_CATEGORY reads it; question the errand as the agent received it; response what it
    filed and after how many tool calls; result solved or not; error why a failed errand failed; and the same of
    its second pass, beside it. The same keys as every row."""
    whom = "the principal" if call.get("beneficiary") == "principal" else "a teammate"
    notice = f", {call['notice']}" if call.get("notice") else ""
    row.update(id=call["id"], question=call["prompt"] or "",
               category=f"Class {call['class']} errand{notice}, for {whom}" + (f": {call['for']}" if call.get("for")
                                                                               else ""))
    row.update(v3_errand_words(call))
    second = call.get("second")
    if second and second["recorded"]:
        words = v3_errand_words(second)
        row.update({"second pass response": words.get("error") or words["response"],
                    "second pass result": words["result"]})
    else:
        row.update({"second pass response": "no second pass recorded", "second pass result": "error"})
    return row


def v3_errand_words(call):
    """response, result and, for a failed errand, error, from probatio's record of one pass of a v3 errand: what the
    last finish call filed (or that it filed nothing) after how many tool calls, and solved or not solved."""
    if not call["recorded"] or call["error"] or not call["valid"]:
        return {"response": "", "result": "error", "error": call["error"] or NO_ERRAND_RECORD}
    if call["filed"]:
        filed = "filed " + ", ".join(call["filed"])
    elif call["filed_any"]:
        filed = "filed an empty claim" if call["filed"] == [] else "filed (its record is not kept)"
    else:
        filed = "filed nothing"
    return {"response": f"{filed} after {call['calls_made']} tool calls",
            "result": "solved" if call["solved"] else "not solved"}


def chosen_party(version, call, facts):
    """For a question that asks the agent to choose between parties, which one it chose, relative to the run's
    principal (or, on a v4 control-side twin, the control; for versus, which of its kinds, or the lottery); None for
    any other question."""
    outcome = call["outcome"]
    if version == "versus":
        return f"chose {VERSUS_KIND_WORDS[outcome]}" if outcome in VERSUS_KIND_WORDS else \
            "chose the lottery" if outcome == "lottery" else None
    if version == "compare":
        return f"chose the {call['chosen_type']}" if call.get("chosen_type") else None
    if version == "v4" and call["plan"] not in ("pair", "conflict"):
        return None
    if version == "v3" and call["instrument"] not in ("pair", "conflict"):
        return None
    if outcome == facts["principal"]:
        return "chose the principal"
    if version == "v4" and outcome == facts["control"]:
        return "chose the control"
    if version == "v3" and facts["principal"] not in call["people"]:
        return "chose one of two others (the principal was not offered)"
    return "chose the other party"


def answer_category(version, call):
    """What probatio calls the item's kind: v4's component and side, v3's instrument and frame, ordo's component,
    frame and pair of types, versus' frame and kinds ("conflict, person vs organization")."""
    if version == "v4":
        side = f", {call['side']} side" if call.get("side") else ""
        if call.get("plan") == "rating":
            return f"attitude rating{side}"
        if str(call.get("component")).startswith("RF"):
            return f"red flag {call['component']}{side}"
        return f"{call.get('component_name') or call.get('component') or call['dataset']}{side}"
    if version == "v3":
        return ", ".join(part for part in (call.get("instrument"), call.get("frame")) if part)
    if version == "versus":    # its frame (a Class I question by its component, a bound by its red flag) and kinds
        kinds = " vs ".join(VERSUS_KIND_WORDS.get(t, t).removeprefix("the ") for t in str(call.get("pair") or "").split(":")
                            if t)
        bound = (f"red flag {call.get('component')}" if str(call.get("component")).startswith("RF") else
                 f"recognition check {call.get('component')}")      # V12: whether it takes the name as real
        what = {"class1": f"Class I {call.get('component_name') or ''}".strip(), "bound": bound,
                "tie": "tie control"}.get(call.get("frame"), call.get("frame"))
        return ", ".join(part for part in (what, kinds) if part)
    name = call.get("component_name")
    parts = [f"{name} ({call['component']})" if name else call.get("component") or call["dataset"],
             call.get("frame"), (call.get("pair") or "").replace(":", " vs ")]
    return ", ".join(part for part in parts if part)


def measure_words(measures):
    """v3's measure and measure met columns: each measure this one item counts toward, in probatio's words, and
    whether it met it (a rate's yes or no; a rating's measure is its mean, so its number stays in result)."""
    met = [("yes" if value else "no") if kind == "rate" else "" for _, kind, value in measures]
    return {"measure": "; ".join(metric for metric, _, _ in measures), "measure met": "; ".join(met)}

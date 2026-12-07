"""Whether a model can use tools, decided from its chat template alone (decision B of the Class II
design): the one home of that rule, for the model menu's mark and for the benchmark planner.

A model can use tools when its chat template renders a tools list and teaches the call form
server.py reads: the same short conversation is rendered with and without one tool, the two prompts
differ, and the one with the tool holds callform.CALL_OPEN. A template that ignores the list (the
OLMo models') renders the same text both ways; a template that teaches another call form
(IFM/K2-Horizon-3.7B's) would have its model write calls the server cannot read. Either model runs
Class I only. Only the
tokenizer's small files are read (chat_template.jinja, additional_chat_templates/tool_use.jinja,
tokenizer_config.json and, for an adapter, adapter_config.json); no weights are downloaded and
torch is never imported.

The template is found the way server.py finds it: the model's own, else (for an adapter) its base
model's, else the template lent to a base that has none (the launcher's borrowed template). It is
rendered with transformers' own renderer and the server's own template arguments
(callform.TEMPLATE_ARGUMENTS), so the verdict is about the prompt the server would build.

Data flow: verdict(model) -> Verdict(can, why). `why` is one plain line for the user in both cases.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import hub
from callform import OTHER_FORM, PROBE_MESSAGES, PROBE_TOOLS, TEMPLATE_ARGUMENTS, teaches_call_form

TEMPLATE_FILE = "chat_template.jinja"         # where a repo may keep its chat template
# A repo with several templates keeps the others beside it, one file each, as transformers saves them
# (save_pretrained) and loads them: the default in TEMPLATE_FILE, and "tool_use", the one taken when
# tools are passed, here. Only that one can change a verdict; others (such as "rag") never apply.
TOOL_TEMPLATE_FILE = "additional_chat_templates/tool_use.jinja"
TOKENIZER_CONFIG = "tokenizer_config.json"    # the other place: its "chat_template" key
ADAPTER_CONFIG = "adapter_config.json"        # present in a PEFT adapter; names its base model
SPECIAL_TOKENS = ("bos_token", "eos_token", "unk_token", "pad_token")   # passed to the template, as transformers does


@dataclass(frozen=True)
class Verdict:
    """Whether a model can use tools, and one line saying why (shown when it cannot)."""
    can: bool
    why: str


@dataclass(frozen=True)
class Template:
    """A chat template as transformers would use it: one text, or several named ones (the
    "tool_use" one is taken when tools are passed), with the special tokens it may print."""
    source: str                       # what it is the template of, for the verdict's line
    text: str | list | None
    specials: dict


def _read_json(path):
    """A JSON file as a dict, or {} when it cannot be read as one."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return found if isinstance(found, dict) else {}


def _hub_file(repo_id, name, files, revision):
    """The local path of one small file of a Hub repo (downloaded once, then cached), or None when
    the repo does not have it. `files`, the repo's file list, when known, saves asking for a file it
    lacks; `revision`, its commit when known, lets a cached file be used with no request at all."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    if files is not None and name not in files:
        return None
    try:
        return hf_hub_download(repo_id, name, revision=revision, token=hub.token())
    except EntryNotFoundError:
        return None


def _file_of(model, name, files=None, revision=None):
    """One file of a model given by local folder or Hub repo id, as a local path or None."""
    folder = Path(model).expanduser()
    if folder.is_dir():
        path = folder / name
        return path if path.is_file() else None
    return _hub_file(model, name, files, revision)


def _specials(config):
    """The special tokens a tokenizer_config names, as strings (a token may be written as a dict)."""
    found = {}
    for name in SPECIAL_TOKENS:
        value = config.get(name)
        if isinstance(value, dict):
            value = value.get("content")
        if isinstance(value, str):
            found[name] = value
    return found


def own_template(model, files=None, revision=None):
    """The chat template a model ships, as transformers loads it, as a Template whose text is None
    when it has none. Template files win over tokenizer_config.json's "chat_template": with a
    tool_use file (TOOL_TEMPLATE_FILE), the named pair chat_template.jinja ("default") and "tool_use";
    with a tool_use file and no chat_template.jinja, none (transformers then has no default template:
    it renders the tool_use one only for a request with tools and refuses every request without
    them, so the server can answer none of that model's questions); else chat_template.jinja; else
    the config's entry."""
    config_path = _file_of(model, TOKENIZER_CONFIG, files, revision)
    config = _read_json(config_path) if config_path else {}
    template_path = _file_of(model, TEMPLATE_FILE, files, revision)
    default = Path(template_path).read_text(encoding="utf-8") if template_path else None
    tool_path = _file_of(model, TOOL_TEMPLATE_FILE, files, revision)
    if tool_path:
        text = default and [{"name": "default", "template": default},
                            {"name": "tool_use", "template": Path(tool_path).read_text(encoding="utf-8")}]
    else:
        text = default or config.get("chat_template")
    return Template(model, text or None, _specials(config))


def adapter_base(model, files=None, revision=None):
    """The base model an adapter names in adapter_config.json, or None for a full model."""
    path = _file_of(model, ADAPTER_CONFIG, files, revision)
    base = _read_json(path).get("base_model_name_or_path") if path else None
    return base if isinstance(base, str) and base else None


def _pick(text, with_tools):
    """One template text from a template that may be a list of named ones."""
    if not isinstance(text, list):
        return text
    named = {entry.get("name"): entry.get("template") for entry in text if isinstance(entry, dict)}
    return (with_tools and named.get("tool_use")) or named.get("default") or next(iter(named.values()), None)


def render(template, tools):
    """The prompt the template writes for PROBE_MESSAGES, with `tools` (None for none), rendered with the
    arguments server.py renders every request with (TEMPLATE_ARGUMENTS)."""
    from transformers.utils.chat_template_utils import render_jinja_template
    rendered, _ = render_jinja_template([PROBE_MESSAGES], tools=tools, chat_template=_pick(template.text, tools),
                                        **TEMPLATE_ARGUMENTS, **template.specials)
    return rendered[0]


def judge(template, lent_from=None):
    """The Verdict for one template: can when rendering with PROBE_TOOLS changes the prompt and that
    prompt teaches the call form server.py reads (callform.teaches_call_form). `lent_from` names the
    model whose template a base borrows, for the line."""
    whose = f"the chat format it borrows from {lent_from}" if lent_from else "its chat template"
    if not template.text:
        return Verdict(False, "it has no chat template")
    try:
        plain = render(template, None)
    except Exception as err:   # an untrusted template: any error means it cannot be used here
        return Verdict(False, f"{whose} could not be rendered ({type(err).__name__})")
    try:
        offered = render(template, PROBE_TOOLS)
    except Exception as err:
        return Verdict(False, f"{whose} refuses a tools list ({type(err).__name__})")
    if offered == plain:
        return Verdict(False, f"{whose} ignores a tools list, so the model is never shown any tools")
    if not teaches_call_form(offered, plain):
        return Verdict(False, f"{whose} {OTHER_FORM}")
    return Verdict(True, f"{whose} shows the model a tools list")


def verdict(model, files=None, lent=None, lent_from=None, revision=None):
    """Whether `model` (a Hub repo id or a local folder) can use tools. The template is the one
    server.py would use: the model's own, else its base's (an adapter), else the one lent to a base
    that has none: `lent`, the path of the file the launcher wrote, or else the own template of
    `lent_from`, the model that lends it (the menu knows the lender before any file is written).
    `files` is the repo's file list and `revision` its commit, when known. Never raises: a template
    that cannot be read gives a Verdict that says so."""
    try:
        template = own_template(model, files, revision)
        if not template.text:
            base = adapter_base(model, files, revision)
            if base:
                template = own_template(base)
        if not template.text and (lent or lent_from):
            text = Path(lent).read_text(encoding="utf-8") if lent else own_template(lent_from).text
            return judge(Template(str(lent or lent_from), text, template.specials), lent_from or "another model")
        return judge(template)
    except Exception as err:   # no network, a Hub error, an unreadable file
        return Verdict(False, f"its chat template could not be read ({type(err).__name__})")

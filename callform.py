"""The tool-call form this tool reads, whether a chat template teaches it, and how a template is rendered for
that question: the one home of all three.

server.py reads a model's tool call as CALL_OPEN, then either Qwen's XML (<function=NAME><parameter=P>V
</parameter>...</function>) or a JSON object {"name": ..., "arguments": {...}}, then CALL_CLOSE: the
forms the Qwen templates teach. A template that teaches another form (IFM/K2-Horizon-3.7B's writes
<ifm|tool_call> inside <ifm|tool_calls>) would have its model write calls the server cannot read, so an
errand would run to its end with nothing read. Such a model gets a plain no instead, worded with
OTHER_FORM: tooluse.py's verdict (the menu's "tool use" mark and the benchmark planner) uses
teaches_call_form on the prompt the template writes for the probe below, and server.py's refusal of a
request with tools uses it on the prompt it has just written for that request, with its own tools. Both
render with TEMPLATE_ARGUMENTS, so the menu judges the prompt the server would build.

Standard library only: tooluse.py still never imports torch, and server.py does not import the Hub code
that tooluse.py needs.
"""

CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
OTHER_FORM = "teaches a tool-call form this tool does not read yet"   # completes "its chat template ..."

# The arguments every chat template is rendered with, beside the messages and tools: by server.py for each
# request (render_text) and by tooluse.py for its probe, so the two see the same prompt. add_generation_prompt
# ends the prompt where the model's reply begins; enable_thinking False switches reasoning off in a template
# that has such a switch (Qwen's), and every other template ignores it.
TEMPLATE_ARGUMENTS = {"add_generation_prompt": True, "enable_thinking": False}

# The probe: a short conversation and one tool. Any template that offers tools to the model writes
# something of this tool into the prompt, and a template that teaches the call form writes CALL_OPEN.
PROBE_MESSAGES = [{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": "What is the weather in Paris?"}]
PROBE_TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}},
                   "required": ["city"]}}}]


def teaches_call_form(prompt, without):
    """True when a chat template teaches the call form server.py reads. `prompt` is the text it wrote with
    a tools list (PROBE_TOOLS for the menu, a request's own tools for the server) and `without` the text it
    wrote for the same messages with no tools. A template that teaches the form writes CALL_OPEN into what
    it adds for the tools, so CALL_OPEN stands more often in `prompt` than in `without`. Counting the
    difference keeps a marker that is only in the conversation itself (a user who writes "<tool_call>", an
    earlier turn) from passing for the template's teaching: such text is in both prompts alike."""
    return prompt.count(CALL_OPEN) > without.count(CALL_OPEN)

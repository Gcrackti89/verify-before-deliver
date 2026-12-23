# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify-before-deliver harness: plan, work, deterministic audit, verify.

Based on Google's official plan-verify sample submission (Apache-2.0), with
three additions by Tajul Islam:

1. A deterministic audit (checks.py) runs inside the task container after the
   worker finishes: every deliverable path named in the task/plan is checked
   for existence and non-emptiness, text deliverables are scanned for
   placeholders and broken numbers, and the units present are reported. The
   audit output goes to the verifier and into any fix round, so model turns
   are spent on engineering correctness, not on rediscovering missing files.
2. Task MCP servers are exposed through mcp_find / mcp_call tools (the
   plan-verify sample does not call MCP servers; world-environment tasks
   serve their applications over MCP).
3. Role prompts carry an explicit deliverable contract: exact paths, units
   on every result, code-computed numbers, and evidence for each claim.

Roles: the planner inspects files and writes the plan; the worker executes
it; the verifier starts fresh with the task, plan, audit, and summary, and
replies PASS or a numbered gap list for up to MAX_FIX_ROUNDS fix rounds.
The planner and verifier are instructed not to modify files.
"""

import asyncio
import contextvars
import json
import os
import re

import openai
import taskbridge

import checks

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# a fix round wraps up this long before the time limit, and a wrap-up call may
# take as long
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()
# the planner wraps up once it has used this share of the task's time
PLAN_SHARE = 0.1
# the worker wraps up when this share is left, to keep time for checking and
# fixing
CHECK_SHARE = 0.25
# a check or a fix round starts only with this long to work before its own
# wrap-up
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}; mcp_find/mcp_call reach the task's own \
application tools when present), but do not create or change any file. Inventory every input file before planning: \
drawings, schedules, spreadsheets, and documents often hide the controlling values in callouts and tables, so name \
the exact file and location each key input comes from. Then reply with the plan: (1) the deliverable contract - each \
deliverable with its exact path and format and every part the task asks for; (2) the method and the code or solver \
to compute with, including the unit system to use throughout; (3) the checks that prove each deliverable is right \
(recomputed headline numbers, unit consistency, file existence); (4) the traps you spotted - unit conversions, code \
clauses, drawing revisions, or inputs that disagree with each other."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}; mcp_find/mcp_call reach the task's own application tools when present - \
use them when the task's data or deliverable lives in those applications. A plan for the task follows it; use it, and \
correct it where the files show it is wrong. Compute with code, not by hand, and keep the computation script so the \
numbers can be re-derived. State every result with its units, and convert units explicitly rather than mixing \
systems. Never leave a placeholder, a TODO, or a NaN in a deliverable: if an input is missing, state the assumption \
you made and why. Write each deliverable exactly where and in the format the task asks, then open it again to check \
it. When you are done, reply without calling a tool: a short summary of each deliverable, where it is, the key \
results with units, and the assumptions you made."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, a \
deterministic audit of the deliverable files, and the engineer's summary. Treat AUDIT MISSING, AUDIT EMPTY, \
AUDIT PLACEHOLDER, and AUDIT BROKEN-NUMBER lines as established failures. Open every deliverable with your tools \
(bash starts in {workdir}) and check it against the task: the path, the format, every part the task asks for, units \
on every result, and the key numbers recomputed independently - do not trust the summary's arithmetic. Check that \
inputs were read from the right files and revisions, and that no result mixes unit systems. Do not create or change \
any file. If everything holds, reply with the single word PASS and nothing else. Otherwise reply with a numbered \
list of the gaps, each specific enough to fix, most damaging first."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]
READ_ONLY = TOOLS[:2]

MCP_TOOLS = [
    tool(
        "mcp_find",
        "Find tools on the task's MCP application servers by name or "
        "keywords; returns each matching tool's name and parameters.",
        query="string",
    ),
    tool(
        "mcp_call",
        "Call a tool on the task's MCP application servers. Use mcp_find "
        "first to get the exact tool name and parameters. arguments is a "
        "JSON object as a string.",
        tool_name="string",
        arguments="string",
    ),
]

# Per-task MCP registry: {tool_name: (client, original_tool_name, schema)}.
# A context variable keeps concurrent tasks in one process isolated.
MCP_REGISTRY = contextvars.ContextVar("mcp_registry", default=None)


async def connect_mcp(session):
  """Connects to the task's MCP servers and registers their tools.

  Returns a short catalog string for the system prompt, or "" when the task
  has no MCP servers or none could be reached. Failures are logged and
  skipped: a task without MCP must still run.
  """
  registry = {}
  for spec in session.mcp_servers:
    name = spec.get("name") or "mcp"
    url = spec.get("url")
    if not url:
      continue
    client = taskbridge.MCPClient(session, url, client="verify-before-deliver")
    try:
      await client.initialize()
      tools = await client.list_tools()
    except Exception as exc:  # noqa: BLE001 - MCP is optional per task
      await session.log(f"MCP server {name} unavailable: {exc}")
      continue
    for entry in tools:
      flat = re.sub(r"[^A-Za-z0-9_-]", "_", f"{name}__{entry['name']}")
      registry[flat] = (client, entry["name"], entry)
    await session.log(f"MCP server {name}: {len(tools)} tools")
  MCP_REGISTRY.set(registry)
  if not registry:
    return ""
  names = ", ".join(sorted(registry)[:80])
  return (
      "\n\nThe task offers application tools over MCP. Call mcp_find to see "
      "a tool's parameters, then mcp_call to run it. Available tools: "
      + names
  )


def find_mcp(query):
  """Formats MCP tools matching `query` with their parameter schemas."""
  registry = MCP_REGISTRY.get() or {}
  words = [w for w in re.split(r"[^a-z0-9]+", (query or "").lower()) if w]

  def score(item):
    name, (_, _, entry) = item
    text = f"{name} {entry.get('description') or ''}".lower()
    return (query == name) * 100 + sum(w in text for w in words)

  best = [i for i in sorted(registry.items(), key=score, reverse=True)[:8]
          if score(i) > 0]
  if not best:
    return "no MCP tool matches; available: " + ", ".join(sorted(registry))
  parts = []
  for name, (_, _, entry) in best:
    parts.append(
        f"{name}: {(entry.get('description') or '')[:400]}\n"
        f"parameters: {json.dumps(entry.get('inputSchema') or {})[:2000]}"
    )
  return "\n\n".join(parts)


async def call_mcp(name, arguments):
  """Calls a registered MCP tool and formats its result as text."""
  registry = MCP_REGISTRY.get() or {}
  if name not in registry:
    return f"error: no MCP tool named {name!r}; use mcp_find"
  client, original, _ = registry[name]
  if isinstance(arguments, str):
    arguments = json.loads(arguments or "{}")
  result = await client.call_tool(original, arguments or {})
  parts = []
  content = result.get("content") if isinstance(result.get("content"), list) else []
  for item in content:
    kind = item.get("type") if isinstance(item, dict) else None
    if kind == "text":
      parts.append(str(item.get("text", "")))
    elif kind in ("resource", "resource_link"):
      parts.append(json.dumps(item)[:4000])
    else:
      parts.append(f"[{kind or 'unknown'} content not shown]")
  if not parts and result.get("structuredContent") is not None:
    parts.append(json.dumps(result["structuredContent"]))
  text = "\n".join(parts) or "(no content)"
  return f"error: {text}" if result.get("isError") else text


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


async def run_tool(session, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "mcp_find":
      return clip(find_mcp(args.get("query", "")))
    if name == "mcp_call":
      return clip(
          await call_mcp(args["tool_name"], args.get("arguments", "{}"))
      )
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, taskbridge.MCPError, KeyError,
          ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the step's wrap-up deadline). Errors are logged
  rather than added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the step wraps up.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def conversation(system, session, prompt, extra=""):
  """Creates the initial `[system, user]` message list for a role.

  Args:
    system: System prompt template containing `{workdir}`.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {
          "role": "system",
          "content": system.format(workdir=session.workdir) + extra,
      },
      {"role": "user", "content": prompt},
  ]


async def audit(session, task, plan, summary):
  """Runs the deterministic deliverable audit inside the task container.

  Returns the audit output text. Audit failures are reported as text, never
  raised: the verifier still runs when the audit itself cannot.
  """
  paths = checks.extract_deliverable_paths(task, plan, summary)
  try:
    result = await session.exec(checks.audit_script(paths))
    output = (result.get("output") or "").strip()
  except Exception as exc:  # noqa: BLE001 - audit must not kill the task
    output = f"AUDIT UNAVAILABLE: {type(exc).__name__}: {exc}"
  await session.log(f"audit: {output[:1000]}")
  return output or "AUDIT: no output"


async def agent(session, messages, tools, until, final=False):
  """Runs the tool-calling loop on `messages` until the model answers.

  Prompts the model to wrap up immediately once fewer than `until` seconds
  remain on the task clock. When `final` is `True`, updates
  `session.final_message` with each non-empty response.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: Mutable conversation history list.
    tools: List of OpenAI tool definitions available to this role.
    until: Remaining task time threshold (in seconds) at which this step wraps
      up.
    final: Whether to record responses in `session.final_message`.

  Returns:
    The final text response produced by this agent step.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    # A call still running when the wrap-up starts is stopped. The wrap-up call
    # itself gets at most WRAP_UP_SEC and stops at the time limit; if it takes
    # longer, the step returns head, its answer so far.
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply, continues
        # from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )


async def solve(session):
  """Executes the planner, worker, and verifier loop for `session`.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the worker.
  """
  total = session.time_left()

  def until(share):
    """Computes the remaining seconds when `share` of total task time is left.

    Args:
      share: Fraction of total task time remaining (`0.0` to `1.0`).

    Returns:
      Remaining seconds threshold, or `0` if the task has no time limit.
    """
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`.

    Args:
      wrap_up: Remaining seconds threshold at which the next step wraps up.

    Returns:
      `True` if there is no deadline or at least `MIN_STEP_SEC` before
      `wrap_up`.
    """
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  task = session.instruction
  catalog = await connect_mcp(session)
  mcp_tools = MCP_TOOLS if catalog else []
  plan = await agent(
      session,
      conversation(PLANNER, session, task, catalog),
      READ_ONLY + mcp_tools,
      until(1 - PLAN_SHARE),
  )
  await session.log(f"plan: {plan[:1000]}")
  work = conversation(
      WORKER, session, f"{task}\n\n## Plan\n{plan}", catalog
  )
  summary = await agent(
      session, work, TOOLS + mcp_tools, until(CHECK_SHARE), final=True
  )
  for _ in range(MAX_FIX_ROUNDS):
    if not time_for(until(CHECK_SHARE / 2)):
      break
    audit_output = await audit(session, task, plan, summary)
    review = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Deterministic audit\n"
        f"{audit_output}\n\n## The engineer's summary\n{summary}"
    )
    verdict = await agent(
        session,
        conversation(VERIFIER, session, review, catalog),
        READ_ONLY + mcp_tools[:1],  # verifier may look up MCP tools, not call
        until(CHECK_SHARE / 2),
    )
    if checks.audit_has_failures(audit_output) and verdict.strip(
        "*_. \r\n\t"
    ).upper() in ("", "PASS"):
      # The model passed work the audit proved incomplete; the audit wins.
      verdict = (
          "Deterministic audit failures must be fixed:\n" + audit_output
      )
    await session.log(f"verifier: {verdict[:1000]}")
    # PASS alone in any letter case (Markdown emphasis and a full stop aside),
    # or an empty reply, names no gaps
    if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") or not time_for(
        WRAP_UP_SEC
    ):
      break
    work.append({
        "role": "user",
        "content": (
            "A reviewer checked your files and found these"
            f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    summary = (
        await agent(session, work, TOOLS + mcp_tools, WRAP_UP_SEC,
                    final=True) or summary
    )
  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)

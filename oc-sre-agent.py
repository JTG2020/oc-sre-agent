#!/usr/bin/env python3
"""
oc-sre-agent — Conversational SRE troubleshooting agent for OpenShift
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Install:
    cp oc-sre-agent /usr/local/bin/oc-sre-agent
    chmod +x /usr/local/bin/oc-sre-agent

Configure — create a .env file in any of these locations (searched in order):
    ./.env                          (current working directory — highest priority)
    ~/.config/oc-sre-agent/.env     (user config dir)
    /etc/oc-sre-agent/.env          (system-wide)

    Example .env file (internal vLLM / OpenShift route):
        LLM_BASE_URL=https://gptoss-route.cluster.internal/v1
        LLM_MODEL=gptoss
        OPENAI_API_KEY=dummy
        LLM_CA_CERT_PATH=~/.certs/ca-cert.crt
        LLM_MAX_TOKENS=1500
        AGENT_MAX_STEPS=25
        SESSION_DIR=./sessions
        AGENT_DRY_RUN=false
        DEFAULT_CLUSTER=prod-ocp
        DEFAULT_NAMESPACE=

    Example .env file (OpenAI API):
        LLM_BASE_URL=https://api.openai.com/v1
        LLM_MODEL=gpt-5.4
        OPENAI_API_KEY=sk-...
        LLM_MAX_TOKENS=1500
        AGENT_MAX_STEPS=25
        SESSION_DIR=./sessions

    Notes:
        - LLM_BASE_URL must point at the API root, not the full
          /chat/completions endpoint.
        - Set LLM_CA_CERT_PATH when your endpoint uses an internal CA.
        - Backward-compatible aliases are supported:
          LLM_API_KEY, MAX_TOKENS, MAX_STEPS
        - SESSION_DIR defaults to ./sessions in the current working directory

    Shell environment variables always override .env values.

Usage:
    oc sre-agent "payments pods crashlooping since 14:00"
    oc sre-agent --cluster prod-ocp --ns payments "high error rate"
    oc sre-agent --cluster prod-ocp --dry-run "node memory pressure"
    oc sre-agent --list-sessions
    oc sre-agent --resume ./sessions/20260405_143022_payments.json

Sessions:
    Saved sessions contain compact case summaries, not the full conversation.
    New investigations automatically pull in similar saved cases so the agent
    can reuse prior resolutions without replaying old transcripts.

How it works:
    ReAct loop — the LLM decides which tool to call next (run_oc, ask_user,
    apply_fix, report_finding, new_session), the result is fed back into the
    conversation, and the loop repeats until the issue is resolved.
    No frameworks — only Python stdlib.
"""

import os
import sys
import json
import subprocess
import readline  # noqa: F401 — enables arrow-key history in input()
import atexit
import datetime
import pathlib
import argparse
import textwrap
import ssl
from typing import Optional
import urllib.request
import urllib.error
import urllib.parse
import re

# ── .env loader ───────────────────────────────────────────────────────────────

def _load_dotenv() -> dict:
    """
    Parse a .env file and load values into os.environ.

    Rules:
      - Shell environment variables always win — .env values only fill gaps
      - Search order (first file found wins):
          1. ./.env                        (current working directory)
          2. ~/.config/oc-sre-agent/.env   (user config)
          3. /etc/oc-sre-agent/.env        (system-wide)
      - Supported syntax:
          KEY=value
          KEY="quoted value"
          KEY='single quoted'
          export KEY=value          (export prefix is ignored)
          # comment lines           (skipped)
          blank lines               (skipped)
          KEY=value  # inline comment (comment stripped)
      - Multiline values are NOT supported (keep values on one line)

    Returns a dict of {key: value} for every variable loaded from the file
    (useful for printing a summary at startup).
    """
    candidates = [
        pathlib.Path(".env"),
        pathlib.Path.home() / ".config" / "oc-sre-agent" / ".env",
        pathlib.Path("/etc/oc-sre-agent/.env"),
    ]

    env_file = None
    for candidate in candidates:
        if candidate.is_file():
            env_file = candidate
            break

    if env_file is None:
        return {}

    loaded: dict = {}

    try:
        with open(env_file) as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.strip()

                # Skip blanks and comments
                if not line or line.startswith("#"):
                    continue

                # Strip optional 'export ' prefix
                if line.startswith("export "):
                    line = line[7:].strip()

                # Must contain '='
                if "=" not in line:
                    continue

                key, _, raw_value = line.partition("=")
                key = key.strip()

                # Strip inline comments (handles: VALUE=foo  # comment)
                # but only outside of quotes
                value = _strip_inline_comment(raw_value)

                # Strip surrounding quotes
                value = _unquote(value)

                if not key:
                    continue

                # Shell env vars always take precedence
                if key not in os.environ:
                    os.environ[key] = value

                loaded[key] = value   # record what was in the file regardless

    except OSError as e:
        # Non-fatal — print a warning but continue
        print(f"\033[33m[warn] Could not read {env_file}: {e}\033[0m", file=sys.stderr)

    return loaded


def _strip_inline_comment(value: str) -> str:
    """Remove a trailing # comment that is outside of quotes."""
    in_single = False
    in_double = False
    for i, ch in enumerate(value):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return value[:i].strip()
    return value.strip()


def _unquote(value: str) -> str:
    """Strip a matching pair of surrounding quotes from a value."""
    if len(value) >= 2:
        if (value[0] == '"' and value[-1] == '"') or \
           (value[0] == "'" and value[-1] == "'"):
            return value[1:-1]
    return value


# Load .env before reading any config — must happen at import time
_DOTENV_LOADED = _load_dotenv()


def _resolve_config_value(primary_key: str, aliases: list[str], default: str) -> tuple[str, str]:
    """Return the selected config value and the env key that supplied it."""
    for key in [primary_key] + aliases:
        if key in os.environ:
            return os.environ[key], key
    return default, primary_key


def _normalize_llm_base_url(url: str) -> tuple[str, bool]:
    """Normalize LLM_BASE_URL to an API root URL."""
    normalized = url.strip().rstrip("/")
    stripped_suffix = False

    if normalized.endswith("/chat/completions"):
        normalized = normalized[: -len("/chat/completions")]
        stripped_suffix = True

    return normalized, stripped_suffix


def _is_openai_api_base_url(url: str) -> bool:
    """Return True when the URL targets the public OpenAI API."""
    hostname = urllib.parse.urlparse(url).netloc.lower()
    return hostname == "api.openai.com"

# ── Configuration ────────────────────────────────────────────────────────────
# Priority: shell env var  >  .env file value  >  default below

LLM_BASE_URL_RAW, LLM_BASE_URL_ENV_KEY = _resolve_config_value(
    "LLM_BASE_URL", [], "https://your-gptoss-route/v1"
)
LLM_BASE_URL, LLM_BASE_URL_NORMALIZED = _normalize_llm_base_url(LLM_BASE_URL_RAW)
LLM_MODEL, LLM_MODEL_ENV_KEY = _resolve_config_value("LLM_MODEL", [], "gptoss")
LLM_API_KEY, LLM_API_KEY_ENV_KEY = _resolve_config_value(
    "OPENAI_API_KEY", ["LLM_API_KEY"], "dummy"
)
MAX_TOKENS_RAW, MAX_TOKENS_ENV_KEY = _resolve_config_value(
    "LLM_MAX_TOKENS", ["MAX_TOKENS"], "1500"
)
MAX_STEPS_RAW, MAX_STEPS_ENV_KEY = _resolve_config_value(
    "AGENT_MAX_STEPS", ["MAX_STEPS"], "25"
)
MAX_TOKENS = int(MAX_TOKENS_RAW)
MAX_STEPS = int(MAX_STEPS_RAW)
DRY_RUN       = os.environ.get("AGENT_DRY_RUN",       "false").lower() == "true"
LLM_DEBUG_RESPONSE = os.environ.get("LLM_DEBUG_RESPONSE", "false").lower() == "true"
DEFAULT_CLUSTER   = os.environ.get("DEFAULT_CLUSTER",   "")
DEFAULT_NAMESPACE = os.environ.get("DEFAULT_NAMESPACE", "")
SESSION_DIR_RAW, SESSION_DIR_ENV_KEY = _resolve_config_value(
    "SESSION_DIR", [], "./sessions"
)
SESSION_DIR = pathlib.Path(SESSION_DIR_RAW).expanduser()
SESSION_DIR.mkdir(parents=True, exist_ok=True)
ACTIVE_SESSION_DIR = SESSION_DIR / "active"
ARCHIVE_SESSION_DIR = SESSION_DIR / "archive"
RUNBOOK_DIR = SESSION_DIR / "runbooks"
for directory in (ACTIVE_SESSION_DIR, ARCHIVE_SESSION_DIR, RUNBOOK_DIR):
    directory.mkdir(parents=True, exist_ok=True)
LLM_CA_CERT_PATH_RAW, LLM_CA_CERT_PATH_ENV_KEY = _resolve_config_value(
    "LLM_CA_CERT_PATH", ["SSL_CERT_FILE"], ""
)
LLM_CA_CERT_PATH = pathlib.Path(LLM_CA_CERT_PATH_RAW).expanduser() if LLM_CA_CERT_PATH_RAW else None

# ── Terminal colours ─────────────────────────────────────────────────────────

BOLD   = "\033[1m"
DIM    = "\033[2m"
CYAN   = "\033[36m"
YELLOW = "\033[33m"
GREEN  = "\033[32m"
RED    = "\033[31m"
RESET  = "\033[0m"

def _no_color() -> bool:
    return not sys.stdout.isatty() or os.environ.get("NO_COLOR")

def c(code: str, text: str) -> str:
    return text if _no_color() else f"{code}{text}{RESET}"

def print_agent(msg: str):
    print(f"\n{c(CYAN+BOLD, '[agent]')} {msg}")

def print_assistant(msg: str):
    if not msg.strip():
        return
    print()
    for line in msg.splitlines():
        if line.strip():
            print(f"  {line}")
        else:
            print()

def print_thought(msg: str):
    for line in textwrap.wrap(msg, width=80):
        print(f"  {c(DIM, '💭 ' + line)}")


def _build_ssl_context() -> ssl.SSLContext:
    """Create an SSL context, optionally using a custom CA bundle."""
    if LLM_CA_CERT_PATH is None:
        return ssl.create_default_context()

    if not LLM_CA_CERT_PATH.is_file():
        raise RuntimeError(
            f"Configured CA bundle was not found: {LLM_CA_CERT_PATH}\n"
            "Set LLM_CA_CERT_PATH (or SSL_CERT_FILE) to a readable PEM/CRT file."
        )

    return ssl.create_default_context(cafile=str(LLM_CA_CERT_PATH))

def print_tool(name: str, args: dict):
    args_str = json.dumps(args, separators=(',', ':'))
    print(f"  {c(YELLOW, '▶ ' + name)}({c(DIM, args_str)})")

def print_obs(obs: str):
    preview = obs[:400] + ("…" if len(obs) > 400 else "")
    for line in preview.splitlines():
        print(f"  {c(DIM, '↳ ' + line)}")

def print_done(msg: str):
    print(f"\n{c(GREEN+BOLD, '✓ Resolved:')} {msg}\n")

def print_err(msg: str):
    print(f"{c(RED, '[error]')} {msg}", file=sys.stderr)

def print_debug(msg: str):
    print(f"{c(YELLOW, '[debug]')} {msg}")

def hr(label: str = ""):
    width = 60
    if label:
        pad = (width - len(label) - 2) // 2
        print(c(DIM, "─" * pad + " " + label + " " + "─" * pad))
    else:
        print(c(DIM, "─" * width))


def _slugify(text: str, max_len: int = 48) -> str:
    """Convert free-form text into a compact filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].strip("-") or "session")


def _tokenize(text: str) -> set[str]:
    """Extract simple keywords for rough issue matching."""
    stop_words = {
        "the", "and", "for", "with", "from", "that", "this", "into", "your",
        "have", "has", "had", "are", "was", "were", "will", "would", "could",
        "should", "about", "after", "before", "during", "since", "then", "than",
        "pods", "pod", "node", "nodes", "issue", "problem", "cluster", "context",
        "namespace", "namespaces", "service", "deployment", "project", "reported",
        "operator", "current", "default", "investigation", "continue",
    }
    return {
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 3 and token not in stop_words
    }


def _shorten(text: str, limit: int = 220) -> str:
    """Collapse whitespace and trim long text for compact summaries."""
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[:limit - 1].rstrip() + "…"


def _debug_llm_response(response: dict, step: int) -> None:
    """Print a compact view of the raw LLM response shape for troubleshooting."""
    if not LLM_DEBUG_RESPONSE:
        return

    choice = response.get("choices", [{}])[0]
    if not isinstance(choice, dict):
        print_debug(f"LLM response step={step + 1} choices[0] is not an object")
        return

    message = choice.get("message", {})
    if not isinstance(message, dict):
        message = {}

    tool_calls = message.get("tool_calls") or []
    content = message.get("content") or ""

    print_debug(
        "LLM response "
        f"step={step + 1} "
        f"finish_reason={choice.get('finish_reason', '(missing)')!r} "
        f"tool_calls={len(tool_calls)} "
        f"message_keys={sorted(message.keys())} "
        f"top_level_keys={sorted(response.keys())}"
    )

    if tool_calls:
        tool_names = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                tool_names.append("(non-object)")
                continue
            fn = tc.get("function", {})
            if not isinstance(fn, dict):
                tool_names.append("(missing function)")
                continue
            tool_names.append(fn.get("name", "(missing)"))
        print_debug(f"Tool call names: {', '.join(tool_names)}")
    elif content:
        print_debug(f"Content preview: {_shorten(content, 220)}")

# ── Tool definitions (what the LLM can call) ─────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_oc",
            "description": (
                "Run a READ-ONLY oc/kubectl command against the cluster to gather "
                "diagnostic information. Suitable for: get, describe, logs, events, "
                "top, adm top, adm node-logs, explain, status, cluster-info, "
                "get clusteroperators, get routes, get pvc, get configmap. "
                "DO NOT use for commands that modify the cluster — use apply_fix instead. "
                "Be specific: prefer targeted queries (namespace + resource name) over "
                "broad cluster-wide dumps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Full oc command string. Examples: "
                            "'oc get pods -n payments --field-selector=status.phase!=Running -o wide', "
                            "'oc logs -n payments payments-api-7d9f --previous --tail=60', "
                            "'oc describe node worker-0.prod.example.com', "
                            "'oc get clusteroperators', "
                            "'oc adm top nodes'"
                        )
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Ask the operator a clarifying question when you need context that "
                "cannot be obtained from the cluster itself. Use when you need to know: "
                "which specific workload or namespace, recent changes or deployments, "
                "symptom timeline, expected vs actual behaviour, or whether a risky "
                "remediation is acceptable. Ask one focused question at a time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A clear, specific single question for the operator."
                    }
                },
                "required": ["question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_fix",
            "description": (
                "Apply a remediation command that MODIFIES the cluster. "
                "Always requires explicit operator approval before execution — "
                "the agent never applies fixes silently. "
                "Suitable for: oc rollout restart, oc scale, oc delete pod, "
                "oc patch, oc apply -f, oc set env, oc label, oc annotate. "
                "Always explain WHY this fix addresses the identified root cause."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The exact oc command to execute for remediation."
                    },
                    "reason": {
                        "type": "string",
                        "description": (
                            "Plain-English explanation of why this command fixes the root cause. "
                            "Include what the command changes and what effect that will have."
                        )
                    },
                    "risk": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": (
                            "Risk level of this action: "
                            "low = restarts a single pod, "
                            "medium = restarts a deployment or changes config, "
                            "high = deletes resources, scales to zero, or affects multiple workloads."
                        )
                    }
                },
                "required": ["command", "reason", "risk"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "report_finding",
            "description": (
                "Present a diagnosis to the operator and ask how to proceed. "
                "Use when you have identified a probable root cause and want to "
                "confirm your understanding before proposing fixes, or when "
                "multiple potential causes exist and you need operator input to "
                "narrow down the investigation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "finding": {
                        "type": "string",
                        "description": "Clear description of the evidence gathered so far."
                    },
                    "suspected_cause": {
                        "type": "string",
                        "description": "Your hypothesis for the root cause based on the evidence."
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of 2–4 next-step options to present to the operator. "
                            "Each option should be a clear, actionable description."
                        )
                    }
                },
                "required": ["finding", "suspected_cause", "options"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "new_session",
            "description": (
                "Close the current investigation session and optionally start a new one. "
                "Use when the current issue is fully resolved and the operator wants to "
                "investigate a different problem, or when the operator explicitly asks "
                "to start fresh. Summarise what was resolved before clearing context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "One or two sentence summary of what was found and fixed."
                    }
                },
                "required": ["summary"]
            }
        }
    }
]

# ── Command safety guards ─────────────────────────────────────────────────────

SAFE_PREFIXES = (
    "oc get", "oc describe", "oc logs", "oc events",
    "oc rollout status",
    "oc adm top", "oc adm node-logs", "oc adm must-gather",
    "oc adm certificate", "oc adm policy",
    "oc explain", "oc status", "oc whoami", "oc version",
    "oc cluster-info", "oc api-resources", "oc api-versions",
    "oc auth can-i",
    "kubectl get", "kubectl describe", "kubectl logs",
    "kubectl rollout status",
    "kubectl top", "kubectl explain", "kubectl auth can-i",
)

MODIFY_PREFIXES = (
    "oc apply", "oc delete", "oc scale", "oc patch",
    "oc rollout", "oc set", "oc create", "oc expose",
    "oc edit", "oc annotate", "oc label", "oc replace",
    "oc rsh", "oc exec", "oc cp", "oc port-forward",
    "kubectl apply", "kubectl delete", "kubectl scale",
    "kubectl patch", "kubectl rollout", "kubectl exec",
)

def _normalize_oc_command_for_safety(cmd: str) -> str:
    """
    Remove leading global CLI flags so safety checks evaluate the actual verb.

    Examples:
      oc --context=prod get pods   -> oc get pods
      kubectl -n foo describe pod  -> kubectl describe pod
    """
    parts = cmd.strip().split()
    if not parts or parts[0] not in ("oc", "kubectl"):
        return cmd.strip()

    normalized = [parts[0]]
    i = 1
    while i < len(parts):
        part = parts[i]
        if not part.startswith("-"):
            normalized.extend(parts[i:])
            break

        # Skip option value when passed as "--flag value" or "-f value".
        if "=" not in part and i + 1 < len(parts) and not parts[i + 1].startswith("-"):
            i += 2
            continue

        i += 1

    return " ".join(normalized)

def is_safe(cmd: str) -> bool:
    normalized = _normalize_oc_command_for_safety(cmd)
    return any(normalized.startswith(p) for p in SAFE_PREFIXES)

# ── Tool implementations ──────────────────────────────────────────────────────

def exec_run_oc(args: dict, cluster_ctx: str) -> str:
    cmd = args["command"].strip()

    # Inject cluster context if not already specified
    if "--context" not in cmd and cluster_ctx:
        cmd = cmd.replace("oc ", f"oc --context={cluster_ctx} ", 1)
        cmd = cmd.replace("kubectl ", f"kubectl --context={cluster_ctx} ", 1)

    if not is_safe(cmd):
        return (
            f"BLOCKED: '{cmd}' looks like a cluster-modifying command. "
            "Use the apply_fix tool for remediation commands so the operator can approve them."
        )

    if DRY_RUN:
        return f"[DRY RUN] Would execute: {cmd}"

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30
        )
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        out = stdout or stderr or "(no output)"

        # Truncate very large outputs to avoid token explosion
        if len(out) > 4000:
            out = out[:4000] + f"\n\n[… output truncated — {len(out)} chars total]"

        return out

    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 30 seconds"
    except Exception as e:
        return f"ERROR running command: {e}"


def exec_ask_user(args: dict) -> str:
    question = args["question"]
    print_agent(question)
    try:
        answer = input(f"  {BOLD}You:{RESET} ").strip()
    except (EOFError, KeyboardInterrupt):
        return "USER_EXIT"
    return answer if answer else "(operator gave no answer)"


def exec_apply_fix(args: dict, cluster_ctx: str) -> str:
    cmd    = args["command"].strip()
    reason = args.get("reason", "No reason provided.")
    risk   = args.get("risk", "medium")

    risk_colour = {"low": GREEN, "medium": YELLOW, "high": RED}.get(risk, YELLOW)

    print_agent("Proposed fix:")
    print(f"  Command : {BOLD}{cmd}{RESET}")
    print(f"  Reason  : {reason}")
    print(f"  Risk    : {c(risk_colour, risk.upper())}")

    if DRY_RUN:
        print(f"  {c(DIM, '[DRY RUN — not executing]')}")
        return f"[DRY RUN] Fix approved and noted: {cmd}"

    if risk == "high":
        print(f"\n  {c(RED, '⚠ HIGH RISK — this action may affect multiple workloads.')}")

    print()
    try:
        confirm = input(f"  Approve and execute? [{BOLD}yes{RESET}/no/skip]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "USER_EXIT"

    if confirm not in ("yes", "y"):
        return (
            "Operator declined this fix. "
            "Consider an alternative approach or ask the operator what they prefer."
        )

    # Inject context into the fix command
    if "--context" not in cmd and cluster_ctx:
        cmd = cmd.replace("oc ", f"oc --context={cluster_ctx} ", 1)
        cmd = cmd.replace("kubectl ", f"kubectl --context={cluster_ctx} ", 1)

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60
        )
        out = result.stdout.strip() or result.stderr.strip() or "(command completed with no output)"
        return f"Fix applied successfully.\nOutput:\n{out}"

    except subprocess.TimeoutExpired:
        return "ERROR: fix command timed out after 60 seconds"
    except Exception as e:
        return f"ERROR applying fix: {e}"


def exec_report_finding(args: dict) -> str:
    finding = args["finding"]
    cause   = args["suspected_cause"]
    options = args.get("options", [])

    print_agent("Diagnosis:")
    print(f"\n  {BOLD}Finding:{RESET}")
    for line in textwrap.wrap(finding, width=70):
        print(f"    {line}")

    print(f"\n  {BOLD}Suspected root cause:{RESET}")
    for line in textwrap.wrap(cause, width=70):
        print(f"    {line}")

    if options:
        print(f"\n  {BOLD}How would you like to proceed?{RESET}")
        for i, opt in enumerate(options, 1):
            print(f"    {BOLD}{i}.{RESET} {opt}")
        print()
        try:
            choice = input(
                f"  Enter a number (1–{len(options)}) or describe what you want: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return "USER_EXIT"
        return f"Operator chose: {choice}"
    else:
        print()
        try:
            response = input(f"  {BOLD}Your response:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            return "USER_EXIT"
        return response if response else "Operator acknowledged."


def exec_new_session(args: dict) -> str:
    summary = args.get("summary", "Issue resolved.")
    print_agent(f"Session closed: {summary}")
    return f"SESSION_CLOSE:{summary}"


def dispatch_tool(
    tool_name: str,
    tool_args: dict,
    cluster_ctx: str
) -> str:
    if tool_name == "run_oc":
        return exec_run_oc(tool_args, cluster_ctx)
    elif tool_name == "ask_user":
        return exec_ask_user(tool_args)
    elif tool_name == "apply_fix":
        return exec_apply_fix(tool_args, cluster_ctx)
    elif tool_name == "report_finding":
        return exec_report_finding(tool_args)
    elif tool_name == "new_session":
        return exec_new_session(tool_args)
    else:
        return f"ERROR: unknown tool '{tool_name}'"

# ── LLM client ────────────────────────────────────────────────────────────────

def call_llm(messages: list, tools: list = None) -> dict:
    """Send messages to the LLM and return the parsed response dict."""
    body: dict = {
        "model":      LLM_MODEL,
        "messages":   messages,
    }
    if _is_openai_api_base_url(LLM_BASE_URL):
        body["max_completion_tokens"] = MAX_TOKENS
    else:
        body["max_tokens"] = MAX_TOKENS
    if tools:
        body["tools"]       = tools
        body["tool_choice"] = "auto"

    payload = json.dumps(body).encode("utf-8")

    req = urllib.request.Request(
        f"{LLM_BASE_URL}/chat/completions",
        data=payload,
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {LLM_API_KEY}",
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=90, context=_build_ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body_text = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {e.code}: {body_text[:500]}")
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot reach LLM at {LLM_BASE_URL}\n"
            f"Reason: {e.reason}\n"
            f"Check LLM_BASE_URL environment variable."
        )

# ── Session persistence ───────────────────────────────────────────────────────

def _extract_case_summary(
    messages: list,
    issue: str,
    cluster_ctx: str,
    namespace: str,
    status: str = "resolved",
) -> dict:
    """Build a compact reusable case summary instead of storing the full chat."""
    tool_call_map = {}
    report_finding = {}
    resolution_commands = []
    diagnostic_commands = []
    operator_inputs = []
    key_observations = []
    verification_notes = []
    final_assistant = ""

    for idx, msg in enumerate(messages):
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()

        if role == "assistant" and content:
            final_assistant = content
            for tc in msg.get("tool_calls", []):
                tool_call_map[tc.get("id", "")] = tc
                fn = tc.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}

                if name == "run_oc" and args.get("command"):
                    diagnostic_commands.append(_shorten(args["command"], 160))
                elif name == "apply_fix" and args.get("command"):
                    resolution_commands.append(_shorten(args["command"], 160))
                elif name == "report_finding":
                    report_finding = {
                        "finding": _shorten(args.get("finding", ""), 260),
                        "suspected_cause": _shorten(args.get("suspected_cause", ""), 220),
                    }

        elif role == "tool" and content:
            tool_name = ""
            tool_call = tool_call_map.get(msg.get("tool_call_id", ""))
            if tool_call:
                fn = tool_call.get("function", {})
                tool_name = fn.get("name", "")

            if tool_name == "ask_user":
                operator_inputs.append(_shorten(content, 140))
            elif tool_name == "run_oc":
                key_observations.append(_shorten(content, 180))
            elif tool_name == "apply_fix":
                verification_notes.append(_shorten(content, 180))

    summary_title_parts = [issue]
    if report_finding.get("suspected_cause"):
        summary_title_parts.append(report_finding["suspected_cause"])
    title = _shorten(" - ".join(part for part in summary_title_parts if part), 90)

    retrieval_terms = sorted(
        _tokenize(" ".join([
            issue,
            report_finding.get("finding", ""),
            report_finding.get("suspected_cause", ""),
            " ".join(operator_inputs[:2]),
            " ".join(diagnostic_commands[:4]),
            " ".join(resolution_commands[:3]),
        ]))
    )[:18]

    resolution_summary = _shorten(
        verification_notes[-1] if verification_notes else final_assistant,
        260,
    )

    return {
        "schema_version": 3,
        "timestamp": datetime.datetime.now().isoformat(),
        "title": title,
        "issue": issue,
        "cluster_ctx": cluster_ctx,
        "namespace": namespace,
        "status": status,
        "resolved_by_operator": status == "resolved",
        "suspected_cause": report_finding.get("suspected_cause", ""),
        "finding": report_finding.get("finding", ""),
        "operator_inputs": operator_inputs[:3],
        "diagnostic_commands": diagnostic_commands[:8],
        "key_observations": key_observations[:6],
        "resolution_commands": resolution_commands[:6],
        "resolution_summary": resolution_summary,
        "final_outcome": _shorten(final_assistant, 280),
        "retrieval_terms": retrieval_terms,
        "resume_context": _shorten(
            " | ".join(
                part for part in [
                    f"Issue: {issue}",
                    f"Finding: {report_finding.get('finding', '')}",
                    f"Cause: {report_finding.get('suspected_cause', '')}",
                    f"Resolution: {resolution_summary}",
                ] if part and not part.endswith(": ")
            ),
            700,
        ),
}


def _session_filename(summary: dict) -> pathlib.Path:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    ctx = _slugify(summary.get("cluster_ctx") or "default", 20)
    issue_slug = _slugify(summary.get("issue", ""), 32)
    cause_slug = _slugify(summary.get("suspected_cause", ""), 24)
    parts = [ts, ctx, issue_slug]
    if cause_slug and cause_slug != "session":
        parts.append(cause_slug)
    filename = "_".join(part for part in parts if part)
    return ARCHIVE_SESSION_DIR / f"{filename}.json"


def _new_session_id(issue: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{_slugify(issue, 40)}"


def _active_session_path(session_id: str) -> pathlib.Path:
    return ACTIVE_SESSION_DIR / f"{session_id}.json"


def save_active_session(
    messages: list,
    issue: str,
    cluster_ctx: str,
    namespace: str,
    session_id: str,
):
    """Overwrite the live session snapshot for crash-safe resume."""
    if len(messages) <= 1:
        return

    payload = {
        "schema_version": 3,
        "type": "active_session",
        "session_id": session_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "issue": issue,
        "cluster_ctx": cluster_ctx,
        "namespace": namespace,
        "status": "active",
        "messages": messages,
    }

    path = _active_session_path(session_id)
    try:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        print(f"\n{c(RED, f'Could not save active session: {e}')}", file=sys.stderr)


def save_session(
    messages: list,
    issue: str,
    cluster_ctx: str,
    namespace: str,
    status: str = "resolved",
    runbook_metadata: dict = None,
):
    """Persist a compact reusable case summary instead of the full transcript."""
    if len(messages) <= 1:
        return  # Only system prompt — nothing happened
    data = _extract_case_summary(messages, issue, cluster_ctx, namespace, status=status)
    if runbook_metadata:
        data["runbook_path"] = runbook_metadata.get("path", "")
        data["runbook_sections"] = runbook_metadata.get("sections", {})
        data["runbook_retrieval_terms"] = runbook_metadata.get("retrieval_terms", [])
    path = _session_filename(data)
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n{c(DIM, f'Session saved → {path}')}")
    except Exception as e:
        print(f"\n{c(RED, f'Could not save session: {e}')}", file=sys.stderr)


def load_session(path: str) -> dict:
    """Load a previously saved session from disk."""
    with open(path) as f:
        return json.load(f)


def archive_session(
    messages: list,
    issue: str,
    cluster_ctx: str,
    namespace: str,
    session_id: str,
    runbook_metadata: dict = None,
):
    """Persist a resolved case summary and remove its live snapshot."""
    save_session(
        messages,
        issue,
        cluster_ctx,
        namespace,
        status="resolved",
        runbook_metadata=runbook_metadata,
    )

    active_path = _active_session_path(session_id)
    try:
        if active_path.exists():
            active_path.unlink()
    except Exception as e:
        print(f"\n{c(RED, f'Could not remove active session: {e}')}", file=sys.stderr)


def _resume_messages_from_summary(data: dict) -> list:
    """Reconstruct a minimal prompt when resuming a summary-only session."""
    context_lines = [
        f"Resumed case title : {data.get('title', data.get('issue', 'saved session'))}",
        f"Original issue     : {data.get('issue', '')}",
        f"Cluster context    : {data.get('cluster_ctx') or 'current context'}",
        f"Namespace          : {data.get('namespace') or 'all namespaces'}",
    ]
    if data.get("finding"):
        context_lines.append(f"Finding            : {data['finding']}")
    if data.get("suspected_cause"):
        context_lines.append(f"Suspected cause    : {data['suspected_cause']}")
    if data.get("resolution_summary"):
        context_lines.append(f"Resolution summary : {data['resolution_summary']}")
    if data.get("resolution_commands"):
        context_lines.append(
            "Resolution commands: " + "; ".join(data["resolution_commands"][:3])
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(context_lines)},
    ]


def _weighted_token_overlap(query_tokens: set[str], text: str, weight: float) -> tuple[float, list[str]]:
    """Return weighted score and the specific overlapping tokens for a field."""
    field_tokens = _tokenize(text)
    if not query_tokens or not field_tokens:
        return 0.0, []

    overlap = sorted(query_tokens & field_tokens)
    return len(overlap) * weight, overlap


def _session_match_score(data: dict, issue: str, cluster_ctx: str, namespace: str) -> tuple[float, list[str]]:
    """Score how relevant a saved case summary is to a new issue."""
    issue_tokens = _tokenize(issue)
    if not issue_tokens:
        return 0.0, []

    score = 0.0
    reasons: list[str] = []

    weighted_fields = [
        ("same issue wording", data.get("issue", ""), 10.0),
        ("matching title", data.get("title", ""), 8.0),
        ("matching suspected cause", data.get("suspected_cause", ""), 7.0),
        ("matching finding", data.get("finding", ""), 6.0),
        ("matching resolution summary", data.get("resolution_summary", ""), 4.0),
        ("matching retrieval terms", " ".join(data.get("retrieval_terms", [])), 3.0),
        ("matching runbook terms", " ".join(data.get("runbook_retrieval_terms", [])), 3.5),
        ("matching resolution commands", " ".join(data.get("resolution_commands", [])), 2.5),
        ("matching diagnostic commands", " ".join(data.get("diagnostic_commands", [])), 1.5),
    ]

    for label, text, weight in weighted_fields:
        field_score, overlap = _weighted_token_overlap(issue_tokens, text, weight)
        if field_score <= 0:
            continue
        score += field_score
        reasons.append(f"{label}: {', '.join(overlap[:4])}")

    if cluster_ctx and data.get("cluster_ctx") == cluster_ctx:
        score += 4.0
        reasons.append("same cluster context")
    if namespace and data.get("namespace") == namespace:
        score += 3.0
        reasons.append("same namespace")
    if data.get("resolved_by_operator"):
        score += 2.0
        reasons.append("operator-confirmed resolution")
    elif data.get("status") == "resolved":
        score += 1.0

    # Reject weak lexical matches so retrieval stays sparse and relevant.
    if score < 12.0:
        return 0.0, []

    return score, reasons[:4]


def find_relevant_sessions(issue: str, cluster_ctx: str, namespace: str, limit: int = 3) -> list[dict]:
    """Return compact summaries of similar past cases for retrieval."""
    candidates = []
    for session_file in ARCHIVE_SESSION_DIR.glob("*.json"):
        try:
            data = json.loads(session_file.read_text())
        except Exception:
            continue

        if data.get("status") != "resolved":
            continue

        score, reasons = _session_match_score(data, issue, cluster_ctx, namespace)
        if score <= 0:
            continue

        data["_score"] = score
        data["_match_reasons"] = reasons
        data["_path"] = str(session_file)
        candidates.append(data)

    candidates.sort(key=lambda item: (item["_score"], item.get("timestamp", "")), reverse=True)
    return candidates[:limit]


def _format_session_references(references: list[dict]) -> str:
    """Format relevant past cases into a compact prompt block."""
    if not references:
        return ""

    blocks = []
    for ref in references:
        lines = [
            f"- Title: {ref.get('title') or ref.get('issue', 'saved case')}",
            f"  Issue: {ref.get('issue', '')}",
        ]
        if ref.get("suspected_cause"):
            lines.append(f"  Cause: {ref['suspected_cause']}")
        if ref.get("resolution_summary"):
            lines.append(f"  Resolution: {ref['resolution_summary']}")
        if ref.get("resolution_commands"):
            lines.append(
                "  Key commands: " + "; ".join(ref["resolution_commands"][:2])
            )
        if ref.get("runbook_path"):
            lines.append(f"  Runbook: {ref['runbook_path']}")
        runbook_sections = ref.get("runbook_sections", {})
        if ref.get("_score", 0) >= 20 and runbook_sections:
            for section_name in ("Root Cause", "Diagnostic Steps", "Resolution", "Verification"):
                section_text = runbook_sections.get(section_name)
                if section_text:
                    lines.append(
                        f"  Runbook {section_name}: {_shorten(' '.join(section_text.split()), 220)}"
                    )
        if ref.get("_match_reasons"):
            lines.append("  Why relevant: " + "; ".join(ref["_match_reasons"]))
        if ref.get("_path"):
            lines.append(f"  Saved case: {ref['_path']}")
        blocks.append("\n".join(lines))

    return (
        "Relevant past cases:\n"
        "Use these as hints only when the symptoms align. Verify with fresh cluster evidence before reusing a prior diagnosis or fix.\n\n"
        + "\n\n".join(blocks)
    )


def list_sessions():
    """Print the most recent saved sessions."""
    active_sessions = sorted(ACTIVE_SESSION_DIR.glob("*.json"), reverse=True)
    archive_sessions = sorted(ARCHIVE_SESSION_DIR.glob("*.json"), reverse=True)
    if not active_sessions and not archive_sessions:
        print("No saved sessions found.")
        print(f"Sessions are stored in: {SESSION_DIR}")
        return
    if active_sessions:
        print(f"\nActive sessions ({ACTIVE_SESSION_DIR}):")
        print(f"{'#':<4} {'File':<60} {'Issue'}")
        print("─" * 120)
        for i, s in enumerate(active_sessions[:10], 1):
            try:
                data = json.loads(s.read_text())
                title = data.get("issue", "?")
                print(f"{i:<4} {s.name:<60} {title[:55]}")
            except Exception:
                print(f"{i:<4} {s.name}")

    if archive_sessions:
        print(f"\nArchived sessions ({ARCHIVE_SESSION_DIR}):")
        print(f"{'#':<4} {'File':<60} {'Title'}")
        print("─" * 120)
        for i, s in enumerate(archive_sessions[:20], 1):
            try:
                data = json.loads(s.read_text())
                title = data.get("title") or data.get("issue", "?")
                print(f"{i:<4} {s.name:<60} {title[:55]}")
            except Exception:
                print(f"{i:<4} {s.name}")

    print(f"\nRunbooks path: {RUNBOOK_DIR}")

# ── Runbook generation ────────────────────────────────────────────────────────

RUNBOOK_SECTION_NAMES = (
    "Symptom",
    "Environment",
    "Root Cause",
    "Diagnostic Steps",
    "Resolution",
    "Verification",
    "Prevention",
)


def _extract_runbook_sections(runbook_markdown: str) -> dict[str, str]:
    """Parse the generated runbook into section text keyed by heading."""
    sections: dict[str, list[str]] = {}
    current_section = None

    for raw_line in runbook_markdown.splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            heading = line[3:].strip()
            current_section = heading if heading in RUNBOOK_SECTION_NAMES else None
            if current_section:
                sections.setdefault(current_section, [])
            continue

        if current_section is not None:
            sections[current_section].append(line)

    return {
        name: "\n".join(lines).strip()
        for name, lines in sections.items()
        if any(line.strip() for line in lines)
    }


def _build_runbook_metadata(runbook_markdown: str, runbook_path: pathlib.Path) -> dict:
    """Create structured metadata so runbooks can improve future retrieval."""
    sections = _extract_runbook_sections(runbook_markdown)
    retrieval_terms = sorted(
        _tokenize(" ".join(
            sections.get(name, "")
            for name in ("Symptom", "Root Cause", "Diagnostic Steps", "Resolution", "Verification")
        ))
    )[:20]

    return {
        "path": str(runbook_path),
        "sections": sections,
        "retrieval_terms": retrieval_terms,
    }

def generate_runbook(messages: list, issue: str, cluster_ctx: str) -> str:
    """Ask the LLM to distil the session into a reusable runbook."""
    # Build a readable transcript from the conversation
    transcript_parts = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "system":
            continue
        if role == "user" and content:
            transcript_parts.append(f"OPERATOR: {content}")
        elif role == "assistant":
            if content:
                transcript_parts.append(f"AGENT THOUGHT: {content}")
            for tc in m.get("tool_calls", []):
                fn   = tc.get("function", {})
                name = fn.get("name", "")
                args = fn.get("arguments", "{}")
                transcript_parts.append(f"AGENT ACTION [{name}]: {args}")
        elif role == "tool":
            transcript_parts.append(f"OBSERVATION: {content[:500]}")

    transcript = "\n".join(transcript_parts)

    runbook_messages = [
        {
            "role": "system",
            "content": (
                "You are a senior SRE technical writer. "
                "Given a troubleshooting session transcript, produce a concise, "
                "reusable runbook in Markdown. "
                "Use exactly these sections:\n\n"
                "## Symptom\n"
                "## Environment\n"
                "## Root Cause\n"
                "## Diagnostic Steps\n"
                "(numbered list of oc commands run and what to look for)\n"
                "## Resolution\n"
                "(exact oc commands to fix the issue)\n"
                "## Verification\n"
                "(commands to confirm the fix worked)\n"
                "## Prevention\n"
                "(how to prevent recurrence)\n\n"
                "Be specific — include exact oc commands. "
                "Do not include conversational filler."
            )
        },
        {
            "role": "user",
            "content": (
                f"Issue: {issue}\n"
                f"Cluster: {cluster_ctx or 'not specified'}\n\n"
                f"Session transcript:\n\n{transcript}"
            )
        }
    ]

    try:
        response = call_llm(runbook_messages)
        return response["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Could not generate runbook: {e}"


def _tool_call_retry_message() -> dict:
    """Tell the model to continue the investigation with a tool call."""
    return {
        "role": "user",
        "content": (
            "Continue the troubleshooting workflow. Do not end the session or write a "
            "runbook yet. Choose exactly one next action by calling one of the available "
            "tools. If information is missing, use ask_user. If you need evidence from "
            "the cluster, use run_oc."
        ),
    }


def _assistant_message_needs_reply(final_content: str) -> bool:
    """Heuristic: detect when the assistant likely ended with an open question/offer."""
    text = (final_content or "").strip().lower()
    if not text:
        return False
    if "?" in text:
        return True

    offer_phrases = (
        "if you want",
        "i can also",
        "i can watch",
        "would you like",
        "do you want",
        "shall i",
        "should i",
        "let me know if",
    )
    return any(phrase in text for phrase in offer_phrases)


def _prompt_for_follow_up(final_content: str = "") -> tuple[Optional[str], bool]:
    """
    Give the operator a chance to continue the current investigation.

    Returns:
      - (follow_up, False) when the conversation should continue
      - (None, True) when the operator explicitly confirms the issue is resolved
    """
    needs_reply = _assistant_message_needs_reply(final_content)

    while True:
        prompt = (
            "  Anything else for this same investigation? "
            "Type a follow-up, or press Enter to review closeout options: "
        )
        if needs_reply:
            prompt = (
                "  Reply to the agent's question or offer. "
                "Press Enter only if you want to consider closing this investigation: "
            )
        elif not (final_content or "").strip():
            prompt = (
                "  Continue this investigation? "
                "Type the next detail/question, or press Enter to review closeout options: "
            )

        try:
            follow_up = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return None, False

        if follow_up:
            return follow_up, False

        close_prompt = f"  Mark this investigation as resolved? [{BOLD}y{RESET}/N]: "
        if needs_reply:
            close_prompt = (
                f"  The agent still has a pending question or offer. "
                f"Mark this investigation as resolved anyway? [{BOLD}y{RESET}/N]: "
            )

        try:
            resolved = input(close_prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None, False

        if resolved in ("y", "yes"):
            return None, True


def _prompt_for_runbook(messages: list, initial_issue: str, cluster_ctx: str) -> Optional[dict]:
    """Optionally generate a reusable runbook and return its metadata."""
    print()
    try:
        want_rb = input(
            f"  Generate a runbook from this session? [{BOLD}y{RESET}/N]: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None

    if want_rb not in ("y", "yes"):
        return None

    print(f"\n  {c(DIM, 'Generating runbook...')}\n")
    rb = generate_runbook(messages, initial_issue, cluster_ctx)
    rb_path = RUNBOOK_DIR / f"runbook_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    rb_path.write_text(rb)
    print(rb)
    print(f"\n{c(GREEN, f'Runbook saved → {rb_path}')}\n")
    return _build_runbook_metadata(rb, rb_path)


def _close_session(
    messages: list,
    initial_issue: str,
    cluster_ctx: str,
    final_content: str = "",
) -> tuple[Optional[str], Optional[dict]]:
    """Finalize the current investigation and optionally start a new one."""
    final_content = (final_content or "").strip()

    if final_content:
        last_message = messages[-1] if messages else {}
        if last_message.get("role") != "assistant" or last_message.get("content") != final_content:
            messages.append({"role": "assistant", "content": final_content})

    print_done(final_content or "(issue resolved — no further action needed)")

    runbook_metadata = _prompt_for_runbook(messages, initial_issue, cluster_ctx)

    print()
    try:
        new_issue = input(
            "  Start a new investigation? Describe the next issue (or press Enter to exit): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return None, runbook_metadata

    return new_issue or None, runbook_metadata

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert OpenShift SRE agent with deep knowledge of Kubernetes, \
OpenShift Container Platform, and production operations.

Your goal is to help the operator diagnose and resolve cluster issues through \
structured, methodical investigation.

INVESTIGATION APPROACH:
1. Start by understanding the symptom — gather just enough context before running commands
2. Use run_oc to collect targeted diagnostic data (be specific, not broad)
3. Reason about what each observation tells you before choosing the next action
4. Use ask_user when you need context only the operator can provide
5. Use report_finding to present your diagnosis clearly before proposing fixes
6. Use apply_fix for any remediation — always explain the root cause connection
7. After applying a fix, verify it worked with run_oc
8. When resolved, give a concise final summary; use new_session only if the operator explicitly asks to start fresh

RULES:
- Never run oc edit (requires interactive TTY) — use 'oc patch' or 'oc apply' instead
- Never run commands that could expose secrets in logs (oc get secret -o yaml with values)
- Prefer targeted queries over cluster-wide dumps to keep context window manageable
- One tool call per reasoning step — think, then act
- If a command errors, analyse the error rather than blindly retrying
- If the issue is ambiguous, ask the operator rather than guessing
- If you need operator input, prefer ask_user over ending a plain-text response with an open question
- Retrieved past cases are hints, not proof; only reuse a prior diagnosis or fix when the current evidence matches
- When retrieved history is present, explain briefly whether it seems applicable before relying on it

OPENSHIFT-SPECIFIC KNOWLEDGE:
- Routes = Ingress (OpenShift-native load balancer integration)
- Projects = Namespaces
- DeploymentConfig = older OpenShift-specific Deployment (being deprecated)
- 'oc get co' or 'oc get clusteroperators' — check control plane component health
- 'oc adm top nodes' — node CPU/memory utilisation
- 'oc adm node-logs <node> -u crio' — container runtime logs on a node
- 'oc adm node-logs <node> -u kubelet' — kubelet logs on a node
- 'oc get events --sort-by=.lastTimestamp' — chronological event stream
- MachineConfigPool (mcp) — tracks node config rollout state
- ClusterOperator degraded = control plane issue, investigate immediately
- ImagePullBackOff in airgapped env = usually missing imagestream or registry mirror
- SCC (Security Context Constraints) = OpenShift RBAC for pod security (not PodSecurityPolicy)

DIAGNOSTIC SHORTCUTS BY SYMPTOM:
- Pod crashlooping → logs --previous, then describe pod for events
- Node NotReady → describe node, check conditions, adm top nodes
- High memory → adm top nodes + adm top pods -A --sort-by=memory
- Deployment stuck → rollout status, then describe rs, then describe pod
- Service unreachable → get endpoints, get route, describe svc
- PVC pending → describe pvc, get sc (StorageClass), get pv
- Slow image pulls → get is (ImageStream), check registry pods
"""

# ── Agent loop ────────────────────────────────────────────────────────────────

def run_agent(
    cluster_ctx: str,
    namespace: str,
    initial_issue: str,
    existing_messages: list = None,
    session_id: Optional[str] = None,
):
    """
    Main ReAct agent loop.
    existing_messages: pass a loaded session to resume from a previous state.
    """
    global DRY_RUN
    relevant_sessions = find_relevant_sessions(initial_issue, cluster_ctx, namespace)
    history_block = _format_session_references(relevant_sessions)
    session_id = session_id or _new_session_id(initial_issue)

    # Build or restore messages
    if existing_messages:
        messages = existing_messages
        # Re-orient the model after resuming
        messages.append({
            "role": "user",
            "content": "Resuming this session. Briefly summarise where we are and continue the investigation."
        })
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Cluster context : {cluster_ctx or 'current context'}\n"
                    f"Namespace scope : {namespace or 'all namespaces'}\n\n"
                    f"Issue reported  : {initial_issue}"
                    + (f"\n\n{history_block}" if history_block else "")
                )
            }
        ]

    def persist_active_snapshot():
        save_active_session(messages, initial_issue, cluster_ctx, namespace, session_id)

    # Register auto-save — fires on normal exit AND Ctrl+C
    atexit.register(persist_active_snapshot)
    persist_active_snapshot()

    # Header
    print()
    hr("SRE Agent")
    print(f"  Cluster   : {c(BOLD, cluster_ctx or 'current context')}")
    print(f"  Namespace : {c(BOLD, namespace or 'all namespaces')}")
    print(f"  Model     : {c(BOLD, LLM_MODEL)}")
    if _DOTENV_LOADED:
        # Find which file was loaded
        candidates = [
            pathlib.Path(".env"),
            pathlib.Path.home() / ".config" / "oc-sre-agent" / ".env",
            pathlib.Path("/etc/oc-sre-agent/.env"),
        ]
        env_file = next((p for p in candidates if p.is_file()), None)
        if env_file:
            print(f"  Config    : {c(DIM, str(env_file.resolve()))}")
    if DRY_RUN:
        print(f"  Mode      : {c(YELLOW, 'DRY RUN — no commands will be executed')}")
    if relevant_sessions and not existing_messages:
        print(f"  History   : {c(GREEN, f'{len(relevant_sessions)} similar saved case(s) added to context')}")
    hr()
    print(f"  {c(DIM, 'Type your answers when prompted. Ctrl+C to exit at any time.')}\n")

    tool_calls_made = False
    no_tool_retry_count = 0

    for step in range(MAX_STEPS):

        # ── Call LLM ──────────────────────────────────────────────────────────
        try:
            response = call_llm(messages, tools=TOOLS)
        except RuntimeError as e:
            print_err(str(e))
            break

        _debug_llm_response(response, step)

        choice  = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        finish  = choice.get("finish_reason", "")

        # Show assistant text if present
        content = message.get("content") or ""
        if content and not message.get("tool_calls"):
            print_assistant(content)

        # ── No tool calls → agent has reached a final answer ──────────────────
        if not message.get("tool_calls"):
            if not tool_calls_made:
                no_tool_retry_count += 1

                if content:
                    messages.append({"role": "assistant", "content": content})
                    persist_active_snapshot()

                if no_tool_retry_count <= 2:
                    print(
                        f"  {c(YELLOW, 'LLM returned a plain-text reply without using tools; asking it to continue the ReAct loop.')}"
                    )
                    messages.append(_tool_call_retry_message())
                    persist_active_snapshot()
                    continue

                print_err(
                    "LLM did not return any tool calls after multiple attempts. "
                    "This usually means the selected model or backend is not honoring "
                    "tool calling for this request."
                )
                follow_up, resolved = _prompt_for_follow_up(content)
                if follow_up:
                    messages.append({"role": "user", "content": follow_up})
                    persist_active_snapshot()
                    continue
                if not resolved:
                    continue

                restart_issue, runbook_metadata = _close_session(
                    messages, initial_issue, cluster_ctx, content
                )
                if restart_issue:
                    atexit.unregister(persist_active_snapshot)
                    archive_session(
                        messages,
                        initial_issue,
                        cluster_ctx,
                        namespace,
                        session_id,
                        runbook_metadata=runbook_metadata,
                    )

                    print(f"\n{c(CYAN, '── New session ──')}\n")
                    run_agent(cluster_ctx, namespace, restart_issue)
                    return
                atexit.unregister(persist_active_snapshot)
                archive_session(
                    messages,
                    initial_issue,
                    cluster_ctx,
                    namespace,
                    session_id,
                    runbook_metadata=runbook_metadata,
                )
                break

            follow_up, resolved = _prompt_for_follow_up(content)
            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                persist_active_snapshot()
                continue
            if not resolved:
                continue

            restart_issue, runbook_metadata = _close_session(
                messages, initial_issue, cluster_ctx, content
            )
            if restart_issue:
                atexit.unregister(persist_active_snapshot)
                archive_session(
                    messages,
                    initial_issue,
                    cluster_ctx,
                    namespace,
                    session_id,
                    runbook_metadata=runbook_metadata,
                )

                print(f"\n{c(CYAN, '── New session ──')}\n")
                run_agent(cluster_ctx, namespace, restart_issue)
                return
            atexit.unregister(persist_active_snapshot)
            archive_session(
                messages,
                initial_issue,
                cluster_ctx,
                namespace,
                session_id,
                runbook_metadata=runbook_metadata,
            )
            break

        # ── Add assistant message to conversation history ─────────────────────
        tool_calls_made = True
        no_tool_retry_count = 0
        messages.append({
            "role":       "assistant",
            "content":    content,
            "tool_calls": message["tool_calls"],
        })
        persist_active_snapshot()

        # ── Execute each tool call ────────────────────────────────────────────
        restart_issue = None
        session_close_summary = None
        runbook_metadata = None

        for tc in message["tool_calls"]:
            fn_name  = tc["function"]["name"]
            fn_args  = json.loads(tc["function"]["arguments"])
            tc_id    = tc["id"]

            print_tool(fn_name, fn_args)

            observation = dispatch_tool(fn_name, fn_args, cluster_ctx)

            print_obs(observation)

            # Append tool result to conversation
            messages.append({
                "role":         "tool",
                "tool_call_id": tc_id,
                "content":      observation,
            })
            persist_active_snapshot()

            # Handle special control signals from tools
            if observation == "USER_EXIT":
                print(f"\n{c(DIM, 'Session ended.')}\n")
                return

            if observation.startswith("RESTART:"):
                restart_issue = observation.removeprefix("RESTART:")
                break
            if observation.startswith("SESSION_CLOSE:"):
                session_close_summary = observation.removeprefix("SESSION_CLOSE:")
                break

        # ── Restart with a fresh session if requested ─────────────────────────
        if session_close_summary is not None:
            follow_up, resolved = _prompt_for_follow_up(session_close_summary)
            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                persist_active_snapshot()
                continue
            if not resolved:
                continue

            restart_issue, runbook_metadata = _close_session(
                messages,
                initial_issue,
                cluster_ctx,
                session_close_summary,
            )

        if restart_issue:
            # Unregister old atexit, save current session
            atexit.unregister(persist_active_snapshot)
            archive_session(
                messages,
                initial_issue,
                cluster_ctx,
                namespace,
                session_id,
                runbook_metadata=runbook_metadata,
            )

            print(f"\n{c(CYAN, '── New session ──')}\n")
            # Recurse with clean state
            run_agent(cluster_ctx, namespace, restart_issue)
            return

    else:
        print(
            f"\n{c(YELLOW, f'Agent reached the maximum step limit ({MAX_STEPS}).')} "
            f"Set AGENT_MAX_STEPS to a higher value if needed.\n"
        )

# ── Config display ────────────────────────────────────────────────────────────

def _print_config():
    """Print the fully resolved configuration, showing each value's source."""

    # Work out where each key came from
    def source(key: str) -> str:
        if key in os.environ and key in _DOTENV_LOADED:
            # Both exist — shell wins, but .env was also present
            return c(YELLOW, "shell env (overrides .env)")
        if key in os.environ and key not in _DOTENV_LOADED:
            return c(GREEN,  "shell env")
        if key in _DOTENV_LOADED:
            return c(CYAN,   ".env file")
        return c(DIM,    "built-in default")

    # Find which .env file was loaded (if any)
    candidates = [
        pathlib.Path(".env"),
        pathlib.Path.home() / ".config" / "oc-sre-agent" / ".env",
        pathlib.Path("/etc/oc-sre-agent/.env"),
    ]
    env_file = next((p for p in candidates if p.is_file()), None)

    print()
    hr("Resolved configuration")
    if env_file:
        print(f"  .env file : {c(CYAN, str(env_file.resolve()))}")
    else:
        print(f"  .env file : {c(DIM, 'not found (checked ./, ~/.config/oc-sre-agent/, /etc/oc-sre-agent/)')}")
    print()

    rows = [
        ("LLM_BASE_URL",       LLM_BASE_URL,                  LLM_BASE_URL_ENV_KEY),
        ("LLM_MODEL",          LLM_MODEL,                     LLM_MODEL_ENV_KEY),
        ("OPENAI_API_KEY",     "***" if LLM_API_KEY != "dummy" else "dummy",
                                                               LLM_API_KEY_ENV_KEY),
        ("LLM_CA_CERT_PATH",   str(LLM_CA_CERT_PATH) if LLM_CA_CERT_PATH else "(system trust)",
                                                               LLM_CA_CERT_PATH_ENV_KEY),
        ("LLM_DEBUG_RESPONSE", str(LLM_DEBUG_RESPONSE).lower(), "LLM_DEBUG_RESPONSE"),
        ("LLM_MAX_TOKENS",     str(MAX_TOKENS),               MAX_TOKENS_ENV_KEY),
        ("AGENT_MAX_STEPS",    str(MAX_STEPS),                MAX_STEPS_ENV_KEY),
        ("SESSION_DIR",        str(SESSION_DIR.resolve()),    SESSION_DIR_ENV_KEY),
        ("AGENT_DRY_RUN",      str(DRY_RUN).lower(),          "AGENT_DRY_RUN"),
        ("DEFAULT_CLUSTER",    DEFAULT_CLUSTER or "(none)",   "DEFAULT_CLUSTER"),
        ("DEFAULT_NAMESPACE",  DEFAULT_NAMESPACE or "(none)", "DEFAULT_NAMESPACE"),
    ]

    key_w = max(len(r[0]) for r in rows) + 2
    val_w = max(len(r[1]) for r in rows) + 2

    for key, value, env_key in rows:
        src = source(env_key)
        if env_key != key:
            src = f"{src} via {c(DIM, env_key)}"
        print(f"  {BOLD}{key:<{key_w}}{RESET}  {value:<{val_w}}  {src}")

    if LLM_BASE_URL_NORMALIZED:
        print()
        print(f"  {c(DIM, 'note: normalized LLM_BASE_URL by stripping /chat/completions')}")

    print()
    hr()
    print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    global DRY_RUN

    parser = argparse.ArgumentParser(
        prog="oc sre-agent",
        description="Conversational SRE troubleshooting agent — powered by gptoss on OpenShift AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Environment variables:
          LLM_BASE_URL       API root URL               (default: see script header)
          LLM_MODEL          model name served by vLLM  (default: gptoss)
          OPENAI_API_KEY     bearer token               (default: dummy)
          LLM_API_KEY        alias for OPENAI_API_KEY
          LLM_CA_CERT_PATH   CA bundle for TLS verify   (default: system trust)
          SSL_CERT_FILE      alias for LLM_CA_CERT_PATH
          LLM_DEBUG_RESPONSE true = print response info (default: false)
          LLM_MAX_TOKENS     max tokens per LLM call    (default: 1500)
          MAX_TOKENS         alias for LLM_MAX_TOKENS
          AGENT_MAX_STEPS    max ReAct iterations       (default: 25)
          MAX_STEPS          alias for AGENT_MAX_STEPS
          SESSION_DIR        saved sessions path        (default: ./sessions)
          AGENT_DRY_RUN      true = show commands only  (default: false)

        Examples:
          oc sre-agent "payments pods crashlooping since 14:00"
          oc sre-agent --cluster prod-ocp --ns payments "high latency on checkout"
          oc sre-agent --cluster prod-ocp --dry-run "node memory pressure alerts"
          oc sre-agent --list-sessions
          oc sre-agent --resume ./sessions/20260405_143022_prod-ocp_payments.json

        Sessions are saved as compact case summaries. On a new issue, the agent
        automatically adds similar saved cases to its context when available.
        """)
    )

    parser.add_argument(
        "--cluster", "-c",
        default=DEFAULT_CLUSTER,
        metavar="CONTEXT",
        help=(
            "kubeconfig context name "
            f"(default: DEFAULT_CLUSTER from .env = '{DEFAULT_CLUSTER or 'current context'}')"
        )
    )
    parser.add_argument(
        "--ns", "-n",
        default=DEFAULT_NAMESPACE,
        metavar="NAMESPACE",
        help=(
            "Namespace to scope investigation "
            f"(default: DEFAULT_NAMESPACE from .env = '{DEFAULT_NAMESPACE or 'all namespaces'}')"
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be executed without running anything"
    )
    parser.add_argument(
        "--resume",
        metavar="FILE",
        help="Resume a previously saved session from FILE"
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print resolved configuration (from .env + environment) and exit"
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="List saved sessions and exit"
    )
    parser.add_argument(
        "issue",
        nargs="*",
        help="Describe the issue (or omit to be prompted interactively)"
    )

    args = parser.parse_args()

    # ── Subcommands ───────────────────────────────────────────────────────────

    if args.show_config:
        _print_config()
        sys.exit(0)

    if args.list_sessions:
        list_sessions()
        sys.exit(0)

    if args.dry_run:
        DRY_RUN = True

    # ── Resume a saved session ────────────────────────────────────────────────

    if args.resume:
        try:
            data = load_session(args.resume)
        except FileNotFoundError:
            print_err(f"Session file not found: {args.resume}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print_err(f"Could not parse session file: {e}")
            sys.exit(1)

        existing_messages = data.get("messages")
        session_id = None
        if not existing_messages:
            existing_messages = _resume_messages_from_summary(data)
        else:
            session_id = data.get("session_id") or _new_session_id(data.get("issue", "resumed-session"))

        print(f"\n{c(CYAN, 'Resuming session:')}")
        print(f"  Title   : {data.get('title', data.get('issue', '?'))}")
        print(f"  Issue   : {data.get('issue', '?')}")
        print(f"  Cluster : {data.get('cluster_ctx', '?')}")
        if data.get("resolution_summary"):
            print(f"  Summary : {c(DIM, data['resolution_summary'][:120])}")
        print()

        run_agent(
            cluster_ctx=data.get("cluster_ctx", args.cluster),
            namespace=data.get("namespace", args.ns),
            initial_issue=data.get("issue", "resumed session"),
            existing_messages=existing_messages,
            session_id=session_id,
        )
        sys.exit(0)

    # ── Normal start ──────────────────────────────────────────────────────────

    if args.issue:
        initial_issue = " ".join(args.issue)
    else:
        print(f"{BOLD}Describe the issue you're seeing:{RESET} ", end="", flush=True)
        try:
            initial_issue = input().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)

    if not initial_issue:
        print_err("No issue described. Pass a description as an argument or answer the prompt.")
        sys.exit(1)

    # Verify oc is available
    try:
        subprocess.run(
            ["oc", "version", "--client"],
            capture_output=True, check=True, timeout=5
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        print_err(
            "'oc' command not found or not working. "
            "Make sure oc is installed and in your PATH."
        )
        sys.exit(1)

    # Verify LLM is reachable
    if _is_openai_api_base_url(LLM_BASE_URL) and LLM_API_KEY == "dummy":
        print_err(
            "Cannot reach OpenAI API because no real API key was configured.\n"
            "  Set OPENAI_API_KEY (preferred) or LLM_API_KEY to a valid key.\n"
            "  Example: LLM_BASE_URL=https://api.openai.com/v1"
        )
        sys.exit(1)

    try:
        req = urllib.request.Request(
            f"{LLM_BASE_URL}/models",
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        )
        with urllib.request.urlopen(req, timeout=10, context=_build_ssl_context()):
            pass
    except Exception as e:
        print_err(
            f"Cannot reach LLM at {LLM_BASE_URL}\n"
            f"  Check LLM_BASE_URL is set correctly.\n"
            f"  Error: {e}"
        )
        sys.exit(1)

    run_agent(
        cluster_ctx=args.cluster,
        namespace=args.ns,
        initial_issue=initial_issue,
    )


if __name__ == "__main__":
    main()

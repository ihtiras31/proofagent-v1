"""Deterministic, sandboxed agent tools: search_docs, python_calc, and fetch_url."""

import ast
import ipaddress
import math
import operator
import re
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from proofagent.rag.retriever import HybridRetriever, RetrievalResult

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
}

_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain"}
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _eval_ast_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("Exponent magnitude exceeds safe limit (1000)")
            if abs(left) > 1e6 and abs(right) > 10:
                raise ValueError("Power base and exponent exceed safe computation bounds")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError(
                "Only direct positional calls to whitelisted math functions are allowed"
            )
        func = _SAFE_MATH_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Function '{node.func.id}' is not whitelisted")
        args = [_eval_ast_node(arg) for arg in node.args]
        return func(*args)

    raise ValueError(f"Disallowed AST expression node: {type(node).__name__}")


def python_calc(expression: str) -> str:
    """Safely evaluate a mathematical expression using Python AST whitelisting."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Empty mathematical expression")
    if len(cleaned) > 300:
        raise ValueError("Expression exceeds 300 character safety limit")

    tree = ast.parse(cleaned, mode="eval")
    result = float(_eval_ast_node(tree))
    if math.isfinite(result) and result.is_integer():
        return str(int(result))
    return f"{result:.6f}".rstrip("0").rstrip(".")


def _validate_public_ip(ip_str: str) -> None:
    ip_obj = ipaddress.ip_address(ip_str)
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise ValueError(f"Blocked non-public IP address: {ip_str}")


def _validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Blocked URL scheme '{parsed.scheme}'; only http/https allowed")
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("URL must include a hostname")
    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise ValueError(f"Blocked internal/localhost hostname: {hostname}")

    try:
        _validate_public_ip(hostname)
    except ValueError as exc:
        if "Blocked non-public IP" in str(exc):
            raise
        # Hostname is not a literal IP; resolve DNS and check every returned address
        try:
            addr_infos = socket.getaddrinfo(hostname, None)
        except socket.gaierror as gai_exc:
            raise ValueError(f"Could not resolve hostname: {hostname}") from gai_exc
        for info in addr_infos:
            resolved_ip = str(info[4][0]).split("%")[0]
            _validate_public_ip(resolved_ip)

    return url.strip()


def fetch_url(url: str, timeout: float = 5.0, max_bytes: int = 200_000) -> str:
    """Fetch public HTTP/HTTPS text content with SSRF, timeout, and size guardrails."""
    safe_url = _validate_public_url(url)

    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        response = client.get(
            safe_url,
            headers={"User-Agent": "ProofAgent/0.1 (+https://github.com/proofagent)"},
        )
        response.raise_for_status()
        raw_bytes = response.content[:max_bytes]

    text = raw_bytes.decode("utf-8", errors="replace")
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:4000]


class ToolRegistry:
    """Registry exposing search_docs, python_calc, and fetch_url to the agent loop."""

    def __init__(self, retriever: HybridRetriever, top_k: int = 4) -> None:
        self.retriever = retriever
        self.top_k = top_k

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, list[RetrievalResult]]:
        """Execute a named tool and return (observation_text, retrieved_chunks)."""
        if name == "search_docs":
            query = str(args.get("query", "")).strip()
            if not query:
                return "Error: 'query' argument is required for search_docs.", []
            hits = self.retriever.search(query, top_k=self.top_k)
            if not hits:
                return "No matching documents found in the knowledge base.", []
            formatted = [
                f"[{hit.chunk.source} | {hit.chunk.page_or_line}] {hit.chunk.text}"
                for hit in hits
            ]
            return "\n\n".join(formatted), hits

        if name == "python_calc":
            expr = str(args.get("expression", "")).strip()
            try:
                value = python_calc(expr)
                return f"Calculation result: {value}", []
            except Exception as exc:
                return f"Calculation error: {exc}", []

        if name == "fetch_url":
            url = str(args.get("url", "")).strip()
            try:
                content = fetch_url(url)
                return content or "Fetched page was empty.", []
            except Exception as exc:
                return f"Fetch blocked or failed: {exc}", []

        return f"Error: Unknown tool '{name}'.", []

"""Safe AST-sandboxed quantitative & scientific tool executor for NeuroRoute."""

from __future__ import annotations

import ast
import math
import operator
import re
import time
from typing import Callable, Dict, List, Optional

from .schemas import ToolExecutionResult


_ALLOWED_BIN_OPS: Dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS: Dict[type, Callable] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: Dict[str, Callable] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "pow": pow,
    "min": min,
    "max": max,
}

_ALLOWED_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_math(expr: str) -> float:
    """Evaluate a pure mathematical expression safely using Python's AST."""
    cleaned = expr.replace("^", "**").replace(",", "").strip()
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return _ALLOWED_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 200:
                raise ValueError("Exponent too large for sandbox.")
            return _ALLOWED_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _ALLOWED_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function: {node.func.id}")
            args = [_eval(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Unsupported syntax node: {type(node).__name__}")

    return _eval(tree)


def detect_tool_type(query: str) -> Optional[str]:
    q = query.lower()
    if any(k in q for k in ("compound interest", "compounded", "amortization", "loan payment")):
        return "financial_calculator"
    if ("sla" in q or "outage" in q or "credit" in q or "penalty" in q) and "$" in query:
        return "sla_credit_calculator"
    if any(k in q for k in ("percent of", "% of", "discount", "penalty on", "credit on", "margin")):
        return "percentage_calculator"
    if any(k in q for k in ("mean", "average", "median", "standard deviation", "std dev", "variance")):
        if len(re.findall(r"\d+(?:\.\d+)?", query)) >= 3:
            return "statistics_engine"
    if re.search(r"\d+(?:\.\d+)?\s*[\+\-\*/\^]\s*\d+(?:\.\d+)?", query):
        return "python_math_sandbox"
    if any(k in q for k in ("calculate", "compute", "solve", "how much is", "what is the value of")):
        if len(re.findall(r"\d+(?:\.\d+)?", query)) >= 2:
            return "python_math_sandbox"
    return None


def execute_tools_for_query(query: str, tool_hint: Optional[str] = None) -> List[ToolExecutionResult]:
    """Run deterministic quantitative tools relevant to the user's prompt."""
    t0 = time.perf_counter()
    results: List[ToolExecutionResult] = []
    q = query.lower()
    tool_kind = tool_hint or detect_tool_type(query)

    # 1. Compound & Simple Interest solver
    if tool_kind == "financial_calculator" or "compound interest" in q:
        principal_m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", query)
        if not principal_m:
            principal_m = re.search(r"(?:on|principal|of)\s+([\d,]+(?:\.\d+)?)", q)
        rate_m = re.search(r"([\d.]+)\s*%", query)
        years_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", q)

        if principal_m and rate_m and years_m:
            p = float(principal_m.group(1).replace(",", ""))
            r = float(rate_m.group(1)) / 100.0
            t = float(years_m.group(1))
            n = 12 if "monthly" in q else (4 if "quarterly" in q else (365 if "daily" in q else 1))
            compound_total = p * ((1 + r / n) ** (n * t))
            compound_interest = compound_total - p
            simple_total = p * (1 + r * t)
            simple_interest = simple_total - p
            diff = compound_total - simple_total
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                ToolExecutionResult(
                    tool_name="financial_calculator",
                    expression=f"P=${p:,.2f}, r={r*100:.2f}%, n={n}/yr, t={t:g}yr",
                    result=(
                        f"Compound Total: ${compound_total:,.2f} (Interest: ${compound_interest:,.2f}) | "
                        f"Simple Total: ${simple_total:,.2f} (Interest: ${simple_interest:,.2f}) | "
                        f"Compounding Advantage: +${diff:,.2f}"
                    ),
                    success=True,
                    latency_ms=latency,
                )
            )
            return results

    # 2. Percentage / SLA penalty / discount calculation
    pct_match = re.search(r"([\d.]+)\s*%\s*(?:of|on)\s*\$?\s*([\d,]+(?:\.\d+)?)", q)
    if pct_match:
        pct = float(pct_match.group(1))
        val = float(pct_match.group(2).replace(",", ""))
        out = (pct / 100.0) * val
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(
            ToolExecutionResult(
                tool_name="percentage_calculator",
                expression=f"{pct}% of {val:,.2f}",
                result=f"{out:,.2f}",
                success=True,
                latency_ms=latency,
            )
        )
        return results

    # SLA credit helper when invoice $ amount appears alongside SLA/penalty
    if ("sla" in q or "outage" in q or "penalty" in q or "credit" in q) and "$" in query:
        amt_m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", query)
        if amt_m:
            inv = float(amt_m.group(1).replace(",", ""))
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                ToolExecutionResult(
                    tool_name="sla_credit_calculator",
                    expression=f"Invoice ${inv:,.2f} across SLA tiers (10% / 25% / 50%)",
                    result=(
                        f"10% Tier (${inv*0.10:,.2f}) | "
                        f"25% Tier (${inv*0.25:,.2f}) | "
                        f"50% Tier (${min(100000.0, inv*0.50):,.2f})"
                    ),
                    success=True,
                    latency_ms=latency,
                )
            )
            return results

    # 3. Statistics Engine
    if tool_kind == "statistics_engine":
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", query)]
        if len(nums) >= 3:
            mean = sum(nums) / len(nums)
            sorted_n = sorted(nums)
            mid = len(sorted_n) // 2
            median = (
                sorted_n[mid]
                if len(sorted_n) % 2 == 1
                else (sorted_n[mid - 1] + sorted_n[mid]) / 2.0
            )
            variance = sum((x - mean) ** 2 for x in nums) / len(nums)
            std_dev = math.sqrt(variance)
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                ToolExecutionResult(
                    tool_name="statistics_engine",
                    expression=f"stats({nums[:10]})",
                    result=(
                        f"n={len(nums)}, mean={mean:.4f}, median={median:.4f}, "
                        f"std_dev={std_dev:.4f}, min={min(nums):g}, max={max(nums):g}"
                    ),
                    success=True,
                    latency_ms=latency,
                )
            )
            return results

    # 4. General Safe AST Expression Evaluator
    expr_matches = re.findall(
        r"(?:sqrt|log|log10|sin|cos|tan|abs|pow)?\s*[\(\d][\d\.\s\+\-\*/\^\(\),]*[\d\)]",
        query,
    )
    for candidate in expr_matches:
        if any(op in candidate for op in ("+", "-", "*", "/", "^", "sqrt", "log", "pow")):
            try:
                val = safe_eval_math(candidate)
                latency = round((time.perf_counter() - t0) * 1000.0, 2)
                formatted = f"{val:,.6f}".rstrip("0").rstrip(".")
                results.append(
                    ToolExecutionResult(
                        tool_name="python_math_sandbox",
                        expression=candidate.strip(),
                        result=formatted,
                        success=True,
                        latency_ms=latency,
                    )
                )
                break
            except Exception:
                continue

    return results

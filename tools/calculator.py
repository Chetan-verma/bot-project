"""
Safe math evaluator — used as a tool by the chatbot.
Uses eval() with a locked-down namespace so users can't do anything sketchy.
"""

import math
import logging

log = logging.getLogger(__name__)

# only these functions/constants are available inside eval()
_SAFE_NS = {
    "__builtins__": {},
    "abs": abs, "round": round, "pow": pow,
    "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "factorial": math.factorial,
    "pi": math.pi, "e": math.e,
}


class Calculator:
    """Evaluate math expressions safely."""

    def calculate(self, expression: str) -> str:
        if not expression or not expression.strip():
            return "Error: empty expression."

        try:
            result = eval(expression, _SAFE_NS)
            return str(result)
        except ZeroDivisionError:
            return "Error: division by zero."
        except SyntaxError:
            return f"Error: invalid syntax in '{expression}'."
        except Exception as e:
            log.warning("calc failed for '%s': %s", expression, e)
            return f"Error: {e}"

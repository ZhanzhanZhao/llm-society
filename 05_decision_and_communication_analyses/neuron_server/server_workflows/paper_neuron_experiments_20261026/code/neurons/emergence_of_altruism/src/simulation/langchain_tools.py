from __future__ import annotations

from typing import Any, Dict, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.simulation.deterministic_tools import (
    compute_collective_utility,
    compute_self_utility,
    evaluate_move_option,
)
from src.simulation.python_repl import run_python_repl


class ComputeSelfUtilityArgs(BaseModel):
    density: float = Field(..., description="Population density of the block")
    utility_m: float = Field(0.5, description="Utility function midpoint parameter")


class ComputeCollectiveUtilityArgs(BaseModel):
    populations: Dict[str, int] = Field(..., description="Population snapshot by block id")
    block_capacity: int = Field(..., description="Maximum residents per block")
    utility_m: float = Field(0.5, description="Utility function midpoint parameter")


class EvaluateMoveOptionArgs(BaseModel):
    current_block: str = Field(..., description="Current block id of the agent")
    target_block: str = Field(..., description="Candidate target block id")
    populations: Dict[str, int] = Field(..., description="Population snapshot by block id")
    block_capacity: int = Field(..., description="Maximum residents per block")
    utility_m: float = Field(0.5, description="Utility function midpoint parameter")


class PythonReplArgs(BaseModel):
    code: str = Field(..., description="Python code to execute in restricted REPL")


def build_langchain_tools(
    *,
    block_capacity: int,
    utility_m: float = 0.5,
    pythonrepl_timeout_ms: int = 1500,
    pythonrepl_max_code_chars: int = 1500,
    pythonrepl_max_output_chars: int = 1200,
):
    def _compute_self_utility(density: float, utility_m: float = utility_m) -> Dict[str, Any]:
        return {"value": compute_self_utility(density=density, utility_m=utility_m)}

    def _compute_collective_utility(
        populations: Dict[str, int],
        block_capacity: int = block_capacity,
        utility_m: float = utility_m,
    ) -> Dict[str, Any]:
        return {
            "value": compute_collective_utility(
                populations=populations,
                block_capacity=block_capacity,
                utility_m=utility_m,
            )
        }

    def _evaluate_move_option(
        current_block: str,
        target_block: str,
        populations: Dict[str, int],
        block_capacity: int = block_capacity,
        utility_m: float = utility_m,
    ) -> Dict[str, Any]:
        return evaluate_move_option(
            current_block=current_block,
            target_block=target_block,
            populations=populations,
            block_capacity=block_capacity,
            utility_m=utility_m,
        )

    def _python_repl(code: str) -> Dict[str, Any]:
        return run_python_repl(
            code=code,
            timeout_ms=pythonrepl_timeout_ms,
            max_code_chars=pythonrepl_max_code_chars,
            max_output_chars=pythonrepl_max_output_chars,
        )

    return [
        StructuredTool.from_function(
            func=_compute_self_utility,
            name="compute_self_utility",
            description="Compute personal utility u(rho) from density.",
            args_schema=ComputeSelfUtilityArgs,
        ),
        StructuredTool.from_function(
            func=_compute_collective_utility,
            name="compute_collective_utility",
            description="Compute total collective utility from a population snapshot.",
            args_schema=ComputeCollectiveUtilityArgs,
        ),
        StructuredTool.from_function(
            func=_evaluate_move_option,
            name="evaluate_move_option",
            description="Evaluate the self and collective consequences of one candidate move.",
            args_schema=EvaluateMoveOptionArgs,
        ),
        StructuredTool.from_function(
            func=_python_repl,
            name="pythonREPL",
            description="Restricted python REPL fallback for calculations that structured tools cannot express.",
            args_schema=PythonReplArgs,
        ),
    ]

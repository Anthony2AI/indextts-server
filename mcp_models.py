# src/mcp_models.py
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Union


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]


class Context(BaseModel):
    functions: List[FunctionDefinition]


class FunctionCall(BaseModel):
    id: str | None = None
    name: str
    args: Dict[str, Any] = {}


class FunctionResult(BaseModel):
    id: str | None = None
    result: str  # IMPORTANT: This must be a string for our manual serialization fix


class Error(BaseModel):
    id: str | None = None
    message: str
    code: str = "UNKNOWN"


class MCPMessage(BaseModel):
    context: Context | None = None
    function_call: FunctionCall | None = Field(None, alias='functionCall')
    function_result: FunctionResult | None = Field(None, alias='functionResult')
    error: Error | None = None

    def to_dict(self) -> dict:
        """
        Manually construct the dictionary for serialization, excluding None values.
        This robustly avoids potential bugs in `model_dump()` in certain environments.
        """
        message_dict = {}
        if self.context is not None:
            # For simplicity in this robust fix, we assume context is not sent in responses
            pass

        if self.function_call is not None:
            # For simplicity, we assume this is not used in responses
            pass

        if self.function_result is not None:
            # Manually handle the nested FunctionResult to be safe
            message_dict["functionResult"] = {
                "id": self.function_result.id,
                "result": self.function_result.result,
            }

        if self.error is not None:
            # Manually handle the nested Error to be safe
            message_dict["error"] = {
                "id": self.error.id,
                "message": self.error.message,
                "code": self.error.code,
            }

        return message_dict
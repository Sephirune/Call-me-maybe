from pydantic import BaseModel, ConfigDict


class ParamFunc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, ParamFunc]
    returns: ParamFunc


class FunctionCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    fn_name: str
    args: dict

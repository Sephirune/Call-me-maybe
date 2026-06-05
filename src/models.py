from pydantic import BaseModel, ConfigDict


class Paramfunc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str


class FunctionDef(BaseModel):
    def_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Paramfunc]
    returns: Paramfunc


class FunctionCall(BaseModel):
    call_config = ConfigDict(extra="forbid")

    prompt: str
    fn_name: str
    args: dict

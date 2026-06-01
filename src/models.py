from pydantic import Basemodel


class Paramfunc(Basemodel):
    type: str


class FunctionDef(Basemodel):
    name: str
    definition: str
    parameters: dict[str, Paramfunc]
    val_ret: Paramfunc


class FunctionCall(Basemodel):
    promt: str
    fn_name: str
    args: dict

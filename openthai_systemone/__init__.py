from .types import Choice, Noul, Score, Point, ChoiceAnswer, NoulAnswer, ScoreAnswer, PointAnswer, ImageInput, SystemOneRequest, SystemOneResponse
from .configuration import OpenThaiSystemOneConfig
from .modeling import OpenThaiSystemOneForDecision
from .formatting import Formatter, SPECIAL_TOKENS, VISION_TOKENS, N_SLOTS, ABSTAIN_SLOT
from .images import ImageRef
from .client import SystemOneClient

from transformers import AutoConfig, AutoModel

try:  # make AutoConfig/AutoModel aware of the architecture when the package is installed
    AutoConfig.register("openthai_systemone", OpenThaiSystemOneConfig)
    AutoModel.register(OpenThaiSystemOneConfig, OpenThaiSystemOneForDecision)
except ValueError:  # already registered (e.g. remote code + package both imported)
    pass

__version__ = "1.0.0.dev0"
__all__ = [
    "Choice", "Noul", "Score", "Point", "ChoiceAnswer", "NoulAnswer", "ScoreAnswer", "PointAnswer", "ImageInput", "ImageRef",
    "SystemOneRequest", "SystemOneResponse",
    "OpenThaiSystemOneConfig", "OpenThaiSystemOneForDecision",
    "Formatter", "SPECIAL_TOKENS", "VISION_TOKENS", "N_SLOTS", "ABSTAIN_SLOT", "SystemOneClient",
]

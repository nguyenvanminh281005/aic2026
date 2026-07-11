from abc import ABC, abstractmethod
from loguru import logger
import torch

class BaseAIModel(ABC):
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @abstractmethod
    def load_model(self):
        """
        Abstract method to load the model. 
        Implementation should set self._model.
        """
        pass

    @abstractmethod
    def predict(self, input_data):
        """
        Abstract method to perform inference.
        """
        pass

    def check_loaded(self):
        if not self.is_loaded:
            logger.warning(f"{self.__class__.__name__} is not loaded. Loading now...")
            self.load_model()
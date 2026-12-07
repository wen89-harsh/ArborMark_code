



















from typing import Union
from utilities.transformers_config import TransformersConfig
from visualization.data_for_visualization import DataForVisualization


class BaseConfig:

    def __init__(self, transformers_config: TransformersConfig, *args, **kwargs) -> None:
        self.config_dict = kwargs
        if transformers_config is not None:
            self.generation_model = transformers_config.model
            self.generation_tokenizer = transformers_config.tokenizer
            self.vocab_size = transformers_config.vocab_size
            self.device = transformers_config.device
            self.gen_kwargs = transformers_config.gen_kwargs
        self.initialize_parameters()

    def initialize_parameters(self) -> None:
        pass

    @property
    def algorithm_name(self) -> str:
        return ""


class BaseWatermark:
    def __init__(self, algorithm_config: str, transformers_config: TransformersConfig, *args, **kwargs) -> None:
        pass

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str: 
        pass

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        

        encoded_prompt = self.config.generation_tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)

        encoded_unwatermarked_text = self.config.generation_model.generate(**encoded_prompt, **self.config.gen_kwargs)

        unwatermarked_text = self.config.generation_tokenizer.batch_decode(encoded_unwatermarked_text, skip_special_tokens=True)[0]
        return unwatermarked_text

    def detect_watermark(self, text:str, return_dict: bool=True, *args, **kwargs) -> Union[tuple, dict]:
        pass

    def get_data_for_visualize(self, text, *args, **kwargs) -> DataForVisualization:
        pass

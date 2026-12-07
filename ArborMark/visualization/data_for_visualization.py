


















from exceptions.exceptions import LengthMismatchError


class DataForVisualization:

    def __init__(self, decoded_tokens: list[str], highlight_values: list, weights: list=None) -> None:
        self.decoded_tokens = decoded_tokens
        self.highlight_values = highlight_values
        self.weights = weights
        if highlight_values is not None:
            if len(self.decoded_tokens) != len(self.highlight_values):
                raise LengthMismatchError(len(self.decoded_tokens), len(self.highlight_values))
        if weights is not None:
            if len(self.decoded_tokens) != len(self.weights):
                raise LengthMismatchError(len(self.decoded_tokens), len(self.weights))
